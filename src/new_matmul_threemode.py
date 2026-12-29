# Copyright (c) 2026 Southeast University.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
from utils import size, Tensor, DataType, dimension_property, normalize_dimension
from typing import List, Tuple, Dict
from operators import Operator
from tile_search import LOOP_ORDERS, bayes_mapping, candidate_tiles
from hardware import HardwareSpec, HW # 全局硬件实例
from modules import device as _device, L2_CACHE_MGR
from math import ceil, log2, floor
import time
import statistics
import numpy as np
import pandas as pd
import os
import copy
from pathlib import Path

# 获取当前文件 (new_matmul_threemode.py) 的绝对路径
current_file_path = Path(__file__).resolve()

# 获取 src 文件夹的路径
src_dir = current_file_path.parent

# 获取项目根目录 (src 的上一级)
root_dir = src_dir.parent

# 定位到 data 文件夹
DATA_DIR = root_dir / "data"


def load_efficiency_dict(csv_path):
    """Load traffic thresholds and efficiency factors in ascending size order."""
    size_key = "traffic_size(KB)"
    table = pd.read_csv(csv_path, usecols=[size_key, "efficiency"], dtype=str)
    if table.empty:
        raise ValueError(f"{csv_path}: empty efficiency profile")
    sizes = pd.to_numeric(table[size_key], errors="coerce")
    factors = pd.to_numeric(table["efficiency"], errors="coerce")
    invalid_size = ~(sizes.ge(0) & sizes.lt(float("inf")))
    if invalid_size.any():
        raise ValueError(f"{csv_path}: invalid {size_key} at row {invalid_size.idxmax() + 2}")
    invalid_factor = ~(factors.gt(0) & factors.le(1))
    if invalid_factor.any():
        row = invalid_factor.idxmax() + 2
        raise ValueError(f"{csv_path}: efficiency must be in (0, 1] at row {row}")
    return sorted(zip(sizes.astype(float), factors.astype(float)), key=lambda point: point[0])


class Matmul(Operator):
    def __init__(self, data_type: DataType):
        super().__init__(0, 0, 0, 0, data_type)
        self.input1_shape = None
        self.input2_shape = None
        self.output_shape = None
        self.look_up_table = None
        self.best_mapping = None
        '''---'''
        self.OUT2L1_eff_list = load_efficiency_dict(DATA_DIR / 'OUT2L1_efficiency.csv')
        self.L12L0A_eff_list = load_efficiency_dict(DATA_DIR / 'l12L0A_efficiency.csv')
        self.L12L0B_eff_list = load_efficiency_dict(DATA_DIR / 'l12L0B_efficiency.csv')
        self.OUT2L1_eff_roofline_list = load_efficiency_dict(DATA_DIR / 'OUT2L1_efficiency - roofline.csv')
        

    def __call__(self, input1: Tensor, input2: Tensor) -> Tensor:
        """Model [..., M, K] × [K, N] with one shared right matrix."""
        if input1.data_type != self.data_type or input2.data_type != self.data_type:
            raise TypeError("Both inputs must match the Matmul data type")
        if len(input1.shape) < 2:
            raise ValueError("Matmul requires a left input of rank at least 2")
        if len(input2.shape) != 2:
            raise ValueError(
                "Matmul requires a shared 2-D right matrix [K, N]. "
                "Use BatchMatMul for paired 3-D inputs."
            )
        if input1.shape[-1] != input2.shape[0]:
            raise ValueError("Matmul inner dimensions K must match")

        self.input1_shape = list(input1.shape)
        self.input2_shape = list(input2.shape)
        self.M = size(self.input1_shape[:-1])
        self.K = self.input1_shape[-1]
        self.N = self.input2_shape[-1]
        self.output_shape = self.input1_shape[:-1] + [self.N]
        output = Tensor(self.output_shape, self.data_type)
        self.computational_graph = self.ComputationalGraph(
            self.M, self.N, self.K, self.data_type
        )
        self.flop_count = 2 * self.M * self.K * self.N
        self.io_count = (self.M * self.K + self.K * self.N + self.M * self.N)*self.data_type.word_size
        return output
    

    def roofline_model(self, chip_type:'HardwareSpec' = HW):
        io_bw   = chip_type.IO_BW
        macs_pc = chip_type.CUBE_MACS_PER_CORE  # 单核心每周期MAC数（4096）
        core_count = chip_type.AI_CORE_COUNT    # 核心数（24）
        clock_freq = chip_type.CLOCK_FREQ # 主频（1.85e9HZ）
        cube_latency=self.flop_count / (chip_type.CUBE_UTILIZATION*macs_pc*2*core_count*clock_freq)
        '''---'''
        # 转换为KB
        traffic_size_kb = self.io_count / 1024
        # 查找对应的效率值（大于等于当前traffic_size_kb的最小key对应的效率）
        OUT2L1_efficiency = 0.2  # 默认值
        for size, eff in self.OUT2L1_eff_list:
            if traffic_size_kb >= size:
                OUT2L1_efficiency = eff
            else:
                break  # 已排序，后续值更大，直接跳出
        
        # io_count 已按数据类型换算为字节，分母为每秒有效传输字节数。
        io_latency = self.io_count / (chip_type.IO_BW['MEM1'] * OUT2L1_efficiency * clock_freq)
        '''---'''
       
        self.roofline_latency = max(
            cube_latency,
            io_latency
        )
        return self.flop_count, chip_type.CUBE_UTILIZATION*macs_pc*2*core_count*clock_freq, cube_latency, io_latency, self.roofline_latency

    def print_latency(self):
        print(
            f"{self.computational_graph.M}, {self.computational_graph.N}, {self.computational_graph.K}, {self.best_latency*1e3:.4f}ms, {self.latency_on_gpu*1e3:.4f}ms, {self.best_latency/self.latency_on_gpu*100:.2f}%",
            flush=True,
        )

    @staticmethod
    def generate_tile_loops(loop_M: int, loop_N: int, loop_K: int, loop_order: str):
        assert loop_order in ["mkn", "mnk", "nkm", "nmk", "knm", "kmn"]
        if loop_order == "mnk":
            for m in range(loop_M):
                for n in range(loop_N):
                    for k in range(loop_K):
                        yield m, n, k
        elif loop_order == "mkn":
            for m in range(loop_M):
                for k in range(loop_K):
                    for n in range(loop_N):
                        yield m, n, k
        elif loop_order == "nmk":
            for n in range(loop_N):
                for m in range(loop_M):
                    for k in range(loop_K):
                        yield m, n, k
        elif loop_order == "nkm":
            for n in range(loop_N):
                for k in range(loop_K):
                    for m in range(loop_M):
                        yield m, n, k
        elif loop_order == "knm":
            for k in range(loop_K):
                for n in range(loop_N):
                    for m in range(loop_M):
                        yield m, n, k
        elif loop_order == "kmn":
            for k in range(loop_K):
                for m in range(loop_M):
                    for n in range(loop_N):
                        yield m, n, k

    class ComputationalGraph:
        dim_m = dimension_property("M")
        dim_n = dimension_property("N")
        dim_k = dimension_property("K")

        def __init__(self, M: int, N: int, K: int, data_type: DataType):
            self.dim_m, self.dim_n, self.dim_k = M, N, K
            self.data_type = data_type

        def display(self):
            print("-" * 10 + " Computational Graph " + "-" * 10)
            print(
                f"M: {self.M}, N: {self.N}, K: {self.K}, word_size(B): {self.data_type.word_size}"
            )

    # 搜索参数仅描述 L1 分块大小和循环顺序。
    class Mapping:
        l1_tile_m = dimension_property("l1_tile_M")
        l1_tile_n = dimension_property("l1_tile_N")
        l1_tile_k = dimension_property("l1_tile_K")

        def __init__(
            self,
            l1_tile_M: int,
            l1_tile_N: int,
            l1_tile_K: int,
            l1_loop_order: str,
        ):
            self.l1_tile_m = l1_tile_M
            self.l1_tile_n = l1_tile_N
            self.l1_tile_k = l1_tile_K
            self.l1_loop_order = l1_loop_order

        def display(self):
            print(f'{"-"*10} Mapping {"-"*10}')
            print(
                f"l1_tile_M: {self.l1_tile_M}, l1_tile_N: {self.l1_tile_N}, l1_tile_K: {self.l1_tile_K}, l1_loop_order: {self.l1_loop_order}"
            )

    @staticmethod
    def find_permutations(n):
        permutations = set()

        for i in range(1, n + 1):
            if n % i == 0:
                for j in range(1, n + 1):
                    if (n // i) % j == 0:
                        k = n // (i * j)
                        permutations.add((i, j, k))

        return list(permutations)
    
    # ================================================================
    # 三种分块搜索模式
    #   fast      使用预设的 2 的幂次候选
    #   exhaustive: 16 的倍数候选（上限=dim 向下取整到 16 的倍数），全量穷举
    #   bayes     : 同 exhaustive 候选空间，贝叶斯优化（scikit-optimize）
    # n_calls 限制 Bayes 模式的评估次数。
    # ================================================================
    def compile_and_simulate(
            self,
            chip_type:'HardwareSpec' = HW,
            compile_mode: str = "exhaustive",
            n_calls: int = 80,
        ):
        graph = self.computational_graph
        shape = (graph.M, graph.N, graph.K)
        if graph.M == 1 or graph.N == 1:
            self.latency = self._vector_latency(chip_type)
            return self.latency
        if compile_mode not in ("fast", "exhaustive", "bayes"):
            raise ValueError(f"compile_mode '{compile_mode}' 不支持，请选择 'fast' / 'exhaustive' / 'bayes'")

        capacity = chip_type.L1_CAPACITY // self.data_type.word_size // 2
        tiles = candidate_tiles(shape, capacity, compile_mode)
        if compile_mode == "bayes":
            valid = list(tiles)
            if not valid:
                raise ValueError(f"[贝叶斯] M={graph.M},N={graph.N},K={graph.K} 下找不到任何合法 tile，请检查 L1 容量设置")

            def evaluate(tile, order):
                return self.simulate(graph, self.Mapping(*tile, order), chip_type)

            tile, order, cycles = bayes_mapping(valid, evaluate, n_calls, chip_type.CLOCK_FREQ)
            mapping = self.Mapping(*tile, order)
        else:
            mapping, cycles = self._enumerate_tiles(tiles, chip_type)
        self.best_mapping = mapping
        self.best_cycle_count = cycles
        self.best_latency = cycles / chip_type.CLOCK_FREQ
        self.latency = self.best_latency
        return self.latency

    def simulate(
            self,
            computational_graph: ComputationalGraph,
            mapping: Mapping,
            chip_type: 'HardwareSpec' = HW,
        ) -> int:

            # 基本参数
            M = computational_graph.M
            N = computational_graph.N
            K = computational_graph.K
            word = computational_graph.data_type.word_size

            l1M = mapping.l1_tile_M
            l1N = mapping.l1_tile_N
            l1K = mapping.l1_tile_K

            # 分块数与边界大小
            M_t = M // l1M; M_r = M % l1M
            N_t = N // l1N; N_r = N % l1N
            K_t = K // l1K; K_r = K % l1K

            tiles_M = (M_t + (1 if M_r else 0))
            tiles_N = (N_t + (1 if N_r else 0))
            tiles_K = (K_t + (1 if K_r else 0))

            #  预计算每类 tile 的 compute 周期 & reduce 周期
            util = max(1e-6, float(getattr(chip_type, 'CUBE_UTILIZATION', 1.0))) 
            macs_pc = float(getattr(chip_type, 'CUBE_MACS_PER_CORE', 4096))
            vec_pc  = max(1, int(getattr(chip_type, 'total_vector_flops_per_cycle', 128)))

            def cc(m, n, k):
                # ceil( M*N*K / (CUBE_MACS_PER_CORE * UTIL) )
                return int(ceil((m*n*k) / (macs_pc * util)))

            def rc(m, n):
                # 归约周期：ceil(M*N / total_vector_flops_per_cycle)
                return int(ceil((m*n) / vec_pc))
            
            def read_l1_to_l0(m,n,k):
                #L1到L0A/LOB的read周期，属于MTE1
                '''---'''
                # 转换为KB
                traffic_size_kb_L0A = m*k*word / 1024
                # 查找对应的效率值（大于等于当前traffic_size_kb的最小key对应的效率）
                L12L0A_efficiency = 0.49  # 默认值
                for size, eff in self.L12L0A_eff_list:
                    if traffic_size_kb_L0A  >= size:
                        L12L0A_efficiency = eff
                    else:
                        break  # 已排序，后续值更大，直接跳出

                read_l1_to_l0A_cycle=m*k*word/(chip_type.IO_BW['L1→L0A']*L12L0A_efficiency)
                '''---'''
                '''---'''
                # 转换为KB
                traffic_size_kb_L0B = k*n*word / 1024
                # 查找对应的效率值（大于等于当前traffic_size_kb的最小key对应的效率）
                L12L0B_efficiency = 0.79  # 默认值
                for size, eff in self.L12L0B_eff_list:
                    if traffic_size_kb_L0B  >= size:
                        L12L0B_efficiency = eff
                    else:
                        break  # 已排序，后续值更大，直接跳出

                read_l1_to_l0B_cycle=k*n*word/(chip_type.IO_BW['L1→L0B']*L12L0B_efficiency)
                '''---'''
                return max(read_l1_to_l0A_cycle,read_l1_to_l0B_cycle)

            baseM = l1M
            baseN = l1N
            baseK = l1K
            m_last = M_r if M_r else l1M
            n_last = N_r if N_r else l1N
            k_last = K_r if K_r else l1K

            # 8类组合（含三边界）
            CC = {
                (0,0,0): cc(baseM, baseN, baseK),
                (1,0,0): cc(m_last, baseN, baseK),
                (0,1,0): cc(baseM, n_last, baseK),
                (0,0,1): cc(baseM, baseN, k_last),
                (1,1,0): cc(m_last, n_last, baseK),
                (1,0,1): cc(m_last, baseN, k_last),
                (0,1,1): cc(baseM, n_last, k_last),
                (1,1,1): cc(m_last, n_last, k_last),
            }
            RC = {
                (0,0): rc(baseM, baseN),
                (1,0): rc(m_last, baseN),
                (0,1): rc(baseM, n_last),
                (1,1): rc(m_last, n_last),
            }
            #L1到L0A/LOB的read周期
            READ_L1_TO_L0 = {
                (0,0,0): read_l1_to_l0(baseM, baseN, baseK),
                (1,0,0): read_l1_to_l0(m_last, baseN, baseK),
                (0,1,0): read_l1_to_l0(baseM, n_last, baseK),
                (0,0,1): read_l1_to_l0(baseM, baseN, k_last),
                (1,1,0): read_l1_to_l0(m_last, n_last, baseK),
                (1,0,1): read_l1_to_l0(m_last, baseN, k_last),
                (0,1,1): read_l1_to_l0(baseM, n_last, k_last),
                (1,1,1): read_l1_to_l0(m_last, n_last, k_last),
            }

            # ---- 预计算 tile 尺寸（用于 IO 统计） ----
            MK_size, KN_size, MN_size = {}, {}, {}
            for mi in range(tiles_M):
                msz = (M_r if (mi == tiles_M-1 and M_r) else l1M)
                for kk in range(tiles_K):
                    ksz = (K_r if (kk == tiles_K-1 and K_r) else l1K)
                    MK_size[(mi,kk)] = msz * ksz
            for kk in range(tiles_K):
                ksz = (K_r if (kk == tiles_K-1 and K_r) else l1K)
                for nj in range(tiles_N):
                    nsz = (N_r if (nj == tiles_N-1 and N_r) else l1N)
                    KN_size[(kk,nj)] = ksz * nsz
            for mi in range(tiles_M):
                msz = (M_r if (mi == tiles_M-1 and M_r) else l1M)
                for nj in range(tiles_N):
                    nsz = (N_r if (nj == tiles_N-1 and N_r) else l1N)
                    MN_size[(mi,nj)] = msz * nsz

            # ---- 批次状态（集合实现） ----
            prev_read_mk: set = set()
            prev_read_kn: set = set()
            prev_read_mn: set = set()
            prev_write_mn: set = set()
            prev_compute_cc  = 0

            total_cycles = 0

            def edge_flags(mi, nj, kk):
                return (1 if (mi==tiles_M-1 and M_r) else 0,
                        1 if (nj==tiles_N-1 and N_r) else 0,
                        1 if (kk==tiles_K-1 and K_r) else 0)
            def edge_flags_mn(mi, nj):
                return (1 if (mi==tiles_M-1 and M_r) else 0,
                        1 if (nj==tiles_N-1 and N_r) else 0)

            # ---- 分块循环（按 loop_order 遍历） ----
            active: list = []
            for m in range(tiles_M) if mapping.l1_loop_order[0] == 'm' else \
                            range(tiles_N) if mapping.l1_loop_order[0] == 'n' else \
                            range(tiles_K):
                for n in range(tiles_N) if mapping.l1_loop_order[1] == 'n' else \
                                range(tiles_K) if mapping.l1_loop_order[1] == 'k' else \
                                range(tiles_M):
                    for k in range(tiles_K) if mapping.l1_loop_order[2] == 'k' else \
                                    range(tiles_M) if mapping.l1_loop_order[2] == 'm' else \
                                    range(tiles_N):
                        # 将 (m,n,k) 映射回标准下标
                        if mapping.l1_loop_order == 'mnk':
                            mi, nj, kk = m, n, k
                        elif mapping.l1_loop_order == 'mkn':
                            mi, kk, nj = m, n, k
                        elif mapping.l1_loop_order == 'nmk':
                            nj, mi, kk = m, n, k
                        elif mapping.l1_loop_order == 'nkm':
                            nj, kk, mi = m, n, k
                        elif mapping.l1_loop_order == 'knm':
                            kk, nj, mi = m, n, k
                        elif mapping.l1_loop_order == 'kmn':
                            kk, mi, nj = m, n, k
                        else:
                            mi, nj, kk = m, n, k

                        active.append((mi, nj, kk))

                        # 批次未满且非最后一个 tile，继续攒批
                        if not (len(active) >= chip_type.AI_CORE_COUNT or
                                (mi == tiles_M-1 and nj == tiles_N-1 and kk == tiles_K-1)):
                            continue

                        # --- 统计当前批次 ---
                        cur_mk: set = set()
                        cur_kn: set = set()
                        cur_mn_read: set = set()
                        cur_mn_write: set = set()
                        cur_max_compute = 0

                        for (mi2, nj2, kk2) in active:
                            cur_mk.add((mi2, kk2))
                            cur_kn.add((kk2, nj2))
                            if kk2 > 0:
                                cur_mn_read.add((mi2, nj2))
                            cur_mn_write.add((mi2, nj2))

                            flg = edge_flags(mi2, nj2, kk2)
                            cc_val = CC[flg]
                            # 分块计算耗时包含 Cube 计算和 L1 到 L0A/L0B 的搬运周期。
                            # 预计算的向量累加开销 RC 未计入批次耗时。
                            cc_val += READ_L1_TO_L0[flg]
                            if cc_val > cur_max_compute:
                                cur_max_compute = cc_val

                        # 新读取的数据量（排除上批缓存/写回中数据）
                        new_mk = cur_mk - prev_read_mk
                        new_kn = cur_kn - prev_read_kn
                        blocked = prev_read_mn | prev_write_mn  # 避免 RAW
                        new_mn = {pair for pair in cur_mn_read if pair not in blocked}

                        cur_read_elems = 0
                        for key in new_mk: cur_read_elems += MK_size[key]
                        for key in new_kn: cur_read_elems += KN_size[key]
                        for key in new_mn: cur_read_elems += MN_size[key]
                        '''---'''
                        # 转换为KB
                        traffic_size_kb = cur_read_elems * word / 1024
                        # 查找对应的效率值（大于等于当前traffic_size_kb的最小key对应的效率）
                        OUT2L1_efficiency = 0.2  # 默认值
                        for size, eff in self.OUT2L1_eff_list:
                            if traffic_size_kb >= size:
                                OUT2L1_efficiency = eff
                            else:
                                break  # 已排序，后续值更大，直接跳出
                        
                        cur_read_cycles = int(ceil((cur_read_elems * word) / (24*chip_type.IO_BW['Real DRAM→L1']*OUT2L1_efficiency)))
                        '''---'''

                        # 上一批次需要写回但本批不再复用的 C
                        prev_write_only = prev_write_mn - cur_mn_read
                        prev_write_elems = 0
                        for key in prev_write_only: prev_write_elems += MN_size[key]
                        '''---'''
                        # 转换为KB
                        traffic_size_kb = prev_write_elems * word / 1024
                        # 查找对应的效率值（大于等于当前traffic_size_kb的最小key对应的效率）
                        OUT2L1_efficiency = 0.2  # 默认值
                        for size, eff in self.OUT2L1_eff_list:
                            if traffic_size_kb >= size:
                                OUT2L1_efficiency = eff
                            else:
                                break  # 已排序，后续值更大，直接跳出

                        prev_write_cycles = int(ceil((prev_write_elems * word) / (24*chip_type.IO_BW['Real DRAM→L1']*OUT2L1_efficiency)))
                        '''---'''

                        total_cycles += max(cur_read_cycles, prev_compute_cc) + prev_write_cycles

                        # 更新状态
                        prev_compute_cc = cur_max_compute
                        prev_read_mk = cur_mk
                        prev_read_kn = cur_kn
                        prev_read_mn = cur_mn_read
                        prev_write_mn = cur_mn_write
                        active.clear()

            # 尾批：完成计算 + 写回
            tail_write_elems = 0
            for key in prev_write_mn:
                tail_write_elems += MN_size[key]
            
            '''---'''
            # 转换为KB
            traffic_size_kb = tail_write_elems * word / 1024
            # 查找对应的效率值（大于等于当前traffic_size_kb的最小key对应的效率）
            OUT2L1_efficiency = 0.2  # 默认值
            for size, eff in self.OUT2L1_eff_list:
                if traffic_size_kb >= size:
                    OUT2L1_efficiency = eff
                else:
                    break  # 已排序，后续值更大，直接跳出

            tail_write_cycles = int(ceil((tail_write_elems * word) / (24*chip_type.IO_BW['Real DRAM→L1']*OUT2L1_efficiency)))
            '''---'''

            total_cycles += prev_compute_cc + tail_write_cycles
            return total_cycles

    
    def _enumerate_tiles(self, tiles, chip_type):
        best_cycles = 2**63 - 1
        best_mapping = None
        for tile in tiles:
            for order in LOOP_ORDERS:
                mapping = self.Mapping(*tile, order)
                cycles = self.simulate(self.computational_graph, mapping, chip_type)
                if cycles < best_cycles:
                    best_cycles = cycles
                    best_mapping = mapping
        return best_mapping, best_cycles

    def _vector_latency(self, chip_type):
        graph = self.computational_graph
        m, n, k = graph.M, graph.N, graph.K
        total_bytes = (m * k + n * k + m * n) * self.data_type.word_size
        efficiency = 0.2
        for threshold, factor in self.OUT2L1_eff_roofline_list:
            if total_bytes / 1024 < threshold:
                break
            efficiency = factor
        io_latency = total_bytes / (chip_type.IO_BW["MEM1"] * chip_type.CLOCK_FREQ * efficiency)
        rate = chip_type.CUBE_UTILIZATION * chip_type.CUBE_MACS_PER_CORE * 2
        compute_latency = 2 * m * n * k / (rate * chip_type.AI_CORE_COUNT * chip_type.CLOCK_FREQ)
        return max(compute_latency, io_latency)

    class L1TileSimulator:
        '''初始化一个L1缓存级分块，并立即计算其在硬件上的执行周期。'''
        def __init__(
            self,
            M: int,                             
            N: int,
            K: int,
            data_type: DataType,
            mapping: "Matmul.Mapping",
            chip_type: 'HardwareSpec' = HW,
        ):
            # 使用当前 L1 分块的实际尺寸，包括边界分块。
            self.M = M
            self.N = N
            self.K = K
            self.compute_cycle_count = self.simulate_l1_tile_compute_cycle_count(M, N, K, data_type, mapping, chip_type)
            

        @staticmethod
        def simulate_l1_tile_compute_cycle_count(
            M: int,
            N: int,
            K: int,
            data_type: DataType,
            mapping: "Matmul.Mapping",
            chip_type: 'HardwareSpec' = HW,
        ):  
            '''1.L1容量校验
            硬件映射：确保分块数据可放入计算核心的片上L1（考虑双缓冲）

                公式：
                L1容量 ≥ (A元素+B元素+C元素) × 数据类型字节数 × 2
                （//2 是因为双缓冲需要两倍空间）'''
            M, N, K = map(normalize_dimension, (M, N, K))
            assert (
                M * K + K * N + M * N  # A(M×K)+B(K×N)+C(M×N)的总元素数
                <= chip_type.L1_CAPACITY // data_type.word_size // 2
            )
            # 每个分块在单个核心上计算，跨核并行由批次调度处理。
            '''2. 计算周期核心逻辑'''
            flop_count = 2 * M * K * N
            compute_cycle_count = ceil(
                flop_count/(chip_type.CUBE_MACS_PER_CORE*2*chip_type.CUBE_UTILIZATION)
            )

            return compute_cycle_count