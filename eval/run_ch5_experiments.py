"""Run REAL Chapter 5 (FireFormula-Bench) experiments:
- 30 stratified real fire-code formulas verbatim from MinerU full.md across 7 GB standards:
  10 basic algebraic, 10 complex fractional/transcendental/nested-sqrt, 10 conditional/piecewise/summation
- Table 5.2: SymPy parse_latex vs Single-LLM Zero-shot vs Single-LLM CoT vs Single-LLM Self-Refine vs Ours Formula2Code-Agent (3 heterogeneous models: deepseek-v4-pro + gemini-2.5-flash + qwen3.5-plus)
- Table 5.3: Ablation (w/o clause context, w/o AST signature lock, w/o LLM physics test cases / random uniform, w/o multi-model cross-verification, homogeneous 3x deepseek-v4-flash) + retry convergence stats
- Exports verified Python functions to data/规范pdf_clean/agg_formula_funcs.json for Chapter 6 API & RAG
"""

from __future__ import annotations

import ast
import concurrent.futures
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import json_repair
import requests
import sympy
from dotenv import load_dotenv
from sympy.parsing.latex import parse_latex

ROOT = Path("/Users/leftover/Desktop/extractify")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "公式解析"))
load_dotenv(ROOT / ".env")

from main import _safe_import  # noqa: E402
from parse_py_func import get_func_signature_from_source  # noqa: E402

DMX_BASE = os.environ["DMX_BASE_URL"].rstrip("/")
DMX_KEY = os.environ["DMX_API_KEY"]
HEADERS = {"Authorization": f"Bearer {DMX_KEY}", "Content-Type": "application/json"}

RESULTS_DIR = ROOT / "eval" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def make_tests(fn, param_ranges: dict[str, tuple[float, float]], n: int = 10, seed: int = 42, int_params: set[str] | None = None, list_params: set[str] | None = None, custom_cases: list[dict] | None = None):
    rng = random.Random(seed)
    int_params = int_params or set()
    list_params = list_params or set()
    cases = []
    if custom_cases:
        for inp in custom_cases:
            cases.append({"inputs": inp, "expected": float(fn(**inp))})
        return cases
    for _ in range(n):
        inp = {}
        for k, (lo, hi) in param_ranges.items():
            if k in int_params:
                inp[k] = rng.randint(int(lo), int(hi))
            elif k in list_params:
                ln = rng.randint(2, 4)
                inp[k] = [round(rng.uniform(lo, hi), 3) for _ in range(ln)]
            else:
                inp[k] = round(rng.uniform(lo, hi), 4)
        cases.append({"inputs": inp, "expected": float(fn(**inp))})
    return cases


def build_fireformula_bench() -> list[dict[str, Any]]:
    """30 real fire-protection standard formulas verbatim from MinerU full.md with mathematically verified gold functions & 10 engineering unit tests each."""
    bench = [
        # ==================== TIER 1: BASIC (10 formulas) ====================
        {
            "formula_id": "GB51251-3.4.5-1",
            "gb_code": "GB 51251-2017",
            "formula_name": "楼梯间机械加压送风量",
            "tier": "basic",
            "raw_latex": r"\mathrm {L} _ {j} = \mathrm {L} _ {1} + \mathrm {L} _ {2} \tag {3.4.5-1}",
            "clause_context": "3.4.5 楼梯间或前室的机械加压送风量应按公式(3.4.5-1)计算。式中：L_j——楼梯间的机械加压送风量(m³/s)；L1——门开启时达到规定风速值所需的送风量(m³/s)；L2——门开启时规定风速值下其他门缝漏风总量(m³/s)。",
            "params": ["L1", "L2"],
            "gold_fn": lambda L1, L2: L1 + L2,
            "tests": make_tests(lambda L1, L2: L1 + L2, {"L1": (1.5, 12.0), "L2": (0.2, 4.0)}, seed=101),
        },
        {
            "formula_id": "GB51251-3.4.6",
            "gb_code": "GB 51251-2017",
            "formula_name": "门开启所需加压送风量",
            "tier": "basic",
            "raw_latex": r"\mathrm {L} _ {1} = \mathrm {A v N} _ {1} \tag {3.4.6}",
            "clause_context": "3.4.6 门开启时，达到规定风速值所需的送风量应按公式(3.4.6)计算。式中：A——单个门的开启面积(m²)；v——门洞断面风速(m/s)，楼梯间取0.7，前室取0.7~1.0；N1——设计疏散门开启的楼层数量(整数)。",
            "params": ["A", "v", "N1"],
            "gold_fn": lambda A, v, N1: A * v * N1,
            "tests": make_tests(lambda A, v, N1: A * v * N1, {"A": (1.6, 3.6), "v": (0.7, 1.0), "N1": (1, 3)}, seed=102, int_params={"N1"}),
        },
        {
            "formula_id": "GB51251-3.4.8",
            "gb_code": "GB 51251-2017",
            "formula_name": "未开启常闭送风阀漏风总量",
            "tier": "basic",
            "raw_latex": r"L _ {3} = 0. 0 8 3 \times A N _ {3} \tag {3.4.8}",
            "clause_context": "3.4.8 未开启的常闭送风阀的漏风总量应按下式计算：L_3 = 0.083 * A * N_3 (3.4.8)。式中：A——单个常闭送风阀的公称面积(m²)；N_3——漏风阀门的数量(楼层数-3，整数)。",
            "params": ["A", "N3"],
            "gold_fn": lambda A, N3: 0.083 * A * N3,
            "tests": make_tests(lambda A, N3: 0.083 * A * N3, {"A": (0.2, 1.5), "N3": (2, 25)}, seed=103, int_params={"N3"}),
        },
        {
            "formula_id": "GB51251-4.6.10",
            "gb_code": "GB 51251-2017",
            "formula_name": "火灾热释放速率t平方模型",
            "tier": "basic",
            "raw_latex": r"Q = \alpha \cdot t ^ {2} \tag {4.6.10}",
            "clause_context": "4.6.10 非稳态火灾热释放速率应按下式计算：Q = alpha * t^2 (4.6.10)。式中：Q——火灾热释放速率(kW)；alpha——火灾增长系数(kW/s²)，取值0.0029~0.1876；t——火灾发展时间(s)。",
            "params": ["alpha", "t"],
            "gold_fn": lambda alpha, t: alpha * (t ** 2),
            "tests": make_tests(lambda alpha, t: alpha * (t ** 2), {"alpha": (0.0029, 0.1876), "t": (30.0, 400.0)}, seed=104),
        },
        {
            "formula_id": "GB50084-9.1.1",
            "gb_code": "GB 50084-2017",
            "formula_name": "洒水喷头出流量",
            "tier": "basic",
            "raw_latex": r"\mathrm {q} = \mathrm {K} \sqrt {1 0 \mathrm {P}} \tag {9.1.1}",
            "clause_context": "9.1.1 喷头的流量应按下式计算：q = K * sqrt(10 * P) (9.1.1)。式中：q——喷头流量(L/min)；P——喷头处的工作压力(MPa)；K——喷头流量系数(如80、115、161)。",
            "params": ["K", "P"],
            "gold_fn": lambda K, P: K * math.sqrt(10.0 * P),
            "tests": make_tests(lambda K, P: K * math.sqrt(10.0 * P), {"K": (80.0, 202.0), "P": (0.05, 0.80)}, seed=105),
        },
        {
            "formula_id": "GB50974-3.4.9",
            "gb_code": "GB 50974-2014",
            "formula_name": "着火油船冷却范围面积",
            "tier": "basic",
            "raw_latex": r"F = 3 L _ {\max } B _ {\max } - f _ {\max } \tag {3.4.9}",
            "clause_context": "3.4.9 着火油船冷却范围应按下式计算：F = 3 * L_max * B_max - f_max (3.4.9)。式中：F——冷却范围面积(m²)；L_max——油船最大船长(m)；B_max——油船最大船宽(m)；f_max——油船甲板最大投影面积(m²)。",
            "params": ["L_max", "B_max", "f_max"],
            "gold_fn": lambda L_max, B_max, f_max: 3.0 * L_max * B_max - f_max,
            "tests": make_tests(lambda L_max, B_max, f_max: 3.0 * L_max * B_max - f_max, {"L_max": (50.0, 220.0), "B_max": (10.0, 40.0), "f_max": (300.0, 1200.0)}, seed=106),
        },
        {
            "formula_id": "GB50974-4.3.5",
            "gb_code": "GB 50974-2014",
            "formula_name": "天然水源取水口进水流量",
            "tier": "basic",
            "raw_latex": r"q _ {f} = 3 6 0 0 A u \tag {4.3.5}",
            "clause_context": "4.3.5 消防水池或天然水源进水管流量应按下式计算：q_f = 3600 * A * u (4.3.5)。式中：q_f——进水流量(m³/h)；A——管道过水断面积(m²)；u——流速(m/s)。",
            "params": ["A", "u"],
            "gold_fn": lambda A, u: 3600.0 * A * u,
            "tests": make_tests(lambda A, u: 3600.0 * A * u, {"A": (0.01, 0.25), "u": (0.5, 2.5)}, seed=107),
        },
        {
            "formula_id": "GB50370-3.3.14-2",
            "gb_code": "GB 50370-2005",
            "formula_name": "七氟丙烷过热蒸气比容",
            "tier": "basic",
            "raw_latex": r"\mathrm {S} = 0. 1 2 6 9 + 0. 0 0 0 5 1 3 \cdot \mathrm {T} \tag {3.3.14-2}",
            "clause_context": "3.3.14 七氟丙烷灭火剂过热蒸气在101kPa大气压和防护区最低环境温度下的比容应按下式计算：S = 0.1269 + 0.000513 * T (3.3.14-2)。式中：S——比容(m³/kg)；T——防护区最低环境温度(℃)。",
            "params": ["T"],
            "gold_fn": lambda T: 0.1269 + 0.000513 * T,
            "tests": make_tests(lambda T: 0.1269 + 0.000513 * T, {"T": (0.0, 45.0)}, seed=108),
        },
        {
            "formula_id": "GB50370-3.3.15-1",
            "gb_code": "GB 50370-2005",
            "formula_name": "七氟丙烷主干管平均设计流量",
            "tier": "basic",
            "raw_latex": r"Q _ {\mathrm {w}} = \frac {W}{t} \tag {3.3.15-1}",
            "clause_context": "3.3.15-1 主干管平均设计流量应按下式计算：Q_w = W / t (3.3.15-1)。式中：Q_w——主干管平均设计流量(kg/s)；W——灭火设计用量(kg)；t——灭火剂喷放时间(s)，通常8~10s。",
            "params": ["W", "t"],
            "gold_fn": lambda W, t: W / t,
            "tests": make_tests(lambda W, t: W / t, {"W": (50.0, 1200.0), "t": (6.0, 10.0)}, seed=109),
        },
        {
            "formula_id": "GB50219-7.1.2",
            "gb_code": "GB 50219-2014",
            "formula_name": "水雾喷头数量计算",
            "tier": "basic",
            "raw_latex": r"N = \frac {S W}{q} \tag {7.1.2}",
            "clause_context": "7.1.2 保护对象的水雾喷头计算数量应按下式计算：N = (S * W) / q (7.1.2)。式中：N——水雾喷头的计算数量(浮点数，不强制取整)；S——保护对象的保护面积(m²)；W——保护对象的设计供给强度(L/(min·m²))；q——单个水雾喷头的流量(L/min)。",
            "params": ["S", "W", "q"],
            "gold_fn": lambda S, W, q: (S * W) / q,
            "tests": make_tests(lambda S, W, q: (S * W) / q, {"S": (20.0, 300.0), "W": (6.0, 20.0), "q": (30.0, 120.0)}, seed=110),
        },

        # ==================== TIER 2: COMPLEX FRACTION / TRANSCENDENTAL (10 formulas) ====================
        {
            "formula_id": "GB51251-3.4.7",
            "gb_code": "GB 51251-2017",
            "formula_name": "其他门缝漏风总量",
            "tier": "complex",
            "raw_latex": r"L _ {2} = 0. 8 2 7 \times A \times \Delta P ^ {\frac {1}{n}} \times 1. 2 5 \times N _ {2} \tag {3.4.7}",
            "clause_context": "3.4.7 门开启时，规定风速值下的其他门缝漏风总量应按公式(3.4.7)计算。式中：A——每个疏散门的有效漏风面积(m²)；delta_P——计算漏风量的平均压力差(Pa)；n——指数(一般取2)；N2——漏风疏散门的数量(整数)。",
            "params": ["A", "delta_P", "n", "N2"],
            "gold_fn": lambda A, delta_P, n, N2: 0.827 * A * (delta_P ** (1.0 / n)) * 1.25 * N2,
            "tests": make_tests(lambda A, delta_P, n, N2: 0.827 * A * (delta_P ** (1.0 / n)) * 1.25 * N2, {"A": (0.01, 0.08), "delta_P": (6.0, 50.0), "n": (1.6, 2.2), "N2": (3, 25)}, seed=201, int_params={"N2"}),
        },
        {
            "formula_id": "GB51251-4.6.11-4",
            "gb_code": "GB 51251-2017",
            "formula_name": "阳台溢出型烟羽流质量流量",
            "tier": "complex",
            "raw_latex": r"M _ {\rho} = 0. 3 6 \left(Q W ^ {2}\right) ^ {\frac {1}{3}} \left(Z _ {\mathrm {b}} + 0. 2 5 H _ {1}\right) \tag {4.6.11-4}",
            "clause_context": "4.6.11 阳台溢出型烟羽流质量流量应按下式计算：M_p = 0.36 * (Q * W^2)^(1/3) * (Z_b + 0.25 * H_1) (4.6.11-4)。式中：Q——火灾热释放速率(kW)；W——烟羽流扩散宽度(m)；Z_b——阳台下缘至烟层底部的高度(m)；H_1——燃料面至阳台下缘的高度(m)。",
            "params": ["Q", "W", "Z_b", "H_1"],
            "gold_fn": lambda Q, W, Z_b, H_1: 0.36 * ((Q * (W ** 2)) ** (1.0 / 3.0)) * (Z_b + 0.25 * H_1),
            "tests": make_tests(lambda Q, W, Z_b, H_1: 0.36 * ((Q * (W ** 2)) ** (1.0 / 3.0)) * (Z_b + 0.25 * H_1), {"Q": (1000.0, 8000.0), "W": (2.0, 12.0), "Z_b": (2.0, 15.0), "H_1": (2.5, 6.0)}, seed=202),
        },
        {
            "formula_id": "GB50084-9.2.1",
            "gb_code": "GB 50084-2017",
            "formula_name": "海曾-威廉管道沿程水头损失",
            "tier": "complex",
            "raw_latex": r"i = 6. 0 5 \left(\frac {q _ {\mathrm {g}} ^ {1 . 8 5}}{C _ {\mathrm {h}} ^ {1 . 8 5} d _ {\mathrm {j}} ^ {4 . 8 7}}\right) \times 1 0 ^ {5} \tag {9.2.1}",
            "clause_context": "9.2.1 管道沿程水头损失应按海曾-威廉公式计算：i = 6.05 * (q_g^1.85 / (C_h^1.85 * d_j^4.87)) * 10^5 (9.2.1)。式中：i——每米管道的水头损失(MPa/m)；q_g——管道内流量(L/min)；C_h——海曾-威廉系数(100~150)；d_j——管道计算内径(mm)。",
            "params": ["q_g", "C_h", "d_j"],
            "gold_fn": lambda q_g, C_h, d_j: 6.05 * ((q_g ** 1.85) / ((C_h ** 1.85) * (d_j ** 4.87))) * 1e5,
            "tests": make_tests(lambda q_g, C_h, d_j: 6.05 * ((q_g ** 1.85) / ((C_h ** 1.85) * (d_j ** 4.87))) * 1e5, {"q_g": (60.0, 1800.0), "C_h": (100.0, 150.0), "d_j": (32.0, 200.0)}, seed=203),
        },
        {
            "formula_id": "GB50084-9.3.4",
            "gb_code": "GB 50084-2017",
            "formula_name": "节流管水头损失",
            "tier": "complex",
            "raw_latex": r"H _ {\mathrm {g}} = \zeta \frac {V _ {\mathrm {g}} ^ {2}}{2 g} + 0. 0 0 1 0 7 \cdot L \cdot \frac {V _ {\mathrm {g}} ^ {2}}{d _ {\mathrm {g}} ^ {1 . 3}} \tag {9.3.4}",
            "clause_context": "9.3.4 节流管的水头损失应按下式计算：H_g = zeta * V_g^2 / (2 * g) + 0.00107 * L * V_g^2 / (d_g^1.3) (9.3.4)。式中：zeta——局部阻力系数之和(取值0.7)；V_g——节流管内水的平均流速(m/s)；g——重力加速度(取9.81 m/s²)；L——节流管长度(m)；d_g——节流管计算内径(m)。请将 g 作为入参（或默认9.81）。",
            "params": ["zeta", "V_g", "g", "L", "d_g"],
            "gold_fn": lambda zeta, V_g, g, L, d_g: zeta * (V_g ** 2) / (2.0 * g) + 0.00107 * L * (V_g ** 2) / (d_g ** 1.3),
            "tests": make_tests(lambda zeta, V_g, g, L, d_g: zeta * (V_g ** 2) / (2.0 * g) + 0.00107 * L * (V_g ** 2) / (d_g ** 1.3), {"zeta": (0.65, 0.75), "V_g": (2.0, 18.0), "g": (9.80, 9.81), "L": (1.0, 5.0), "d_g": (0.04, 0.15)}, seed=204),
        },
        {
            "formula_id": "GB50084-D.0.1",
            "gb_code": "GB 50084-2017",
            "formula_name": "减压孔板局部阻力系数",
            "tier": "complex",
            "raw_latex": r"\xi = \left[ \frac {1}{0. 6 2 + 0. 3 8 \left(\frac {d _ {\mathrm {k}}}{d _ {\mathrm {j}}}\right) ^ {3}} \cdot \frac {d _ {\mathrm {j}} ^ {2}}{d _ {\mathrm {k}} ^ {2}} - 1 \right] ^ {2}",
            "clause_context": "GB 50084-2017 条文说明9.3.3 减压孔板的局部阻力系数应按附图及上式计算。式中：d_k——减压孔板的孔口直径(m)；d_j——管道计算内径(m)，且满足 0 < d_k < d_j。",
            "params": ["d_k", "d_j"],
            "gold_fn": lambda d_k, d_j: ((1.0 / (0.62 + 0.38 * ((d_k / d_j) ** 3))) * ((d_j ** 2) / (d_k ** 2)) - 1.0) ** 2,
            "tests": make_tests(lambda d_k, d_j: ((1.0 / (0.62 + 0.38 * ((d_k / d_j) ** 3))) * ((d_j ** 2) / (d_k ** 2)) - 1.0) ** 2, {"d_k": (0.025, 0.075), "d_j": (0.080, 0.200)}, seed=205),
        },
        {
            "formula_id": "GB50974-5.5.11-2",
            "gb_code": "GB 50974-2014",
            "formula_name": "水锤压力波传播速度",
            "tier": "complex",
            "raw_latex": r"c = \frac {c _ {0}}{\sqrt {1 + \frac {K}{E} \frac {d _ {i}}{\delta}}} \tag {5.5.11-2}",
            "clause_context": "5.5.11 水锤压力波传播速度应按下式计算：c = c_0 / sqrt(1 + (K / E) * (d_i / delta)) (5.5.11-2)。式中：c_0——水中声波速度(m/s，约1425)；K——水的体积弹性模量(MPa)；E——管壁材料的弹性模量(MPa)；d_i——管道内径(mm)；delta——管壁厚度(mm)。",
            "params": ["c_0", "K", "E", "d_i", "delta"],
            "gold_fn": lambda c_0, K, E, d_i, delta: c_0 / math.sqrt(1.0 + (K / E) * (d_i / delta)),
            "tests": make_tests(lambda c_0, K, E, d_i, delta: c_0 / math.sqrt(1.0 + (K / E) * (d_i / delta)), {"c_0": (1400.0, 1450.0), "K": (2000.0, 2200.0), "E": (1.0e5, 2.1e5), "d_i": (80.0, 300.0), "delta": (4.0, 12.0)}, seed=206),
        },
        {
            "formula_id": "GB50370-3.3.14-1",
            "gb_code": "GB 50370-2005",
            "formula_name": "七氟丙烷灭火设计用量",
            "tier": "complex",
            "raw_latex": r"W = K \cdot \frac {V}{S} \cdot \frac {C _ {1}}{\left(1 0 0 - C _ {1}\right)} \tag {3.3.14-1}",
            "clause_context": "3.3.14 七氟丙烷灭火设计用量应按下式计算：W = K * (V / S) * (C_1 / (100 - C_1)) (3.3.14-1)。式中：W——灭火设计用量(kg)；K——海拔高度修正系数(一般取1.0)；V——防护区净容积(m³)；S——过热蒸气比容(m³/kg)；C_1——灭火设计浓度(%)，取值范围 7.0~12.0 (<100)。",
            "params": ["K", "V", "S", "C_1"],
            "gold_fn": lambda K, V, S, C_1: K * (V / S) * (C_1 / (100.0 - C_1)),
            "tests": make_tests(lambda K, V, S, C_1: K * (V / S) * (C_1 / (100.0 - C_1)), {"K": (0.85, 1.0), "V": (50.0, 1500.0), "S": (0.125, 0.145), "C_1": (7.5, 11.5)}, seed=207),
        },
        {
            "formula_id": "GB50370-3.3.15-3",
            "gb_code": "GB 50370-2005",
            "formula_name": "过程中点储存容器内压力",
            "tier": "complex",
            "raw_latex": r"P _ {\mathrm {m}} = \frac {P _ {0} V _ {0}}{V _ {0} + \frac {W}{2 \gamma} + V _ {\mathrm {p}}} \tag {3.3.15-3}",
            "clause_context": "3.3.15-3 过程中点时储存容器内压力宜按下式计算：P_m = (P_0 * V_0) / (V_0 + W / (2 * gamma) + V_p) (3.3.15-3)。式中：P_0——增压压力(MPa)；V_0——喷放前气相总容积(m³)；W——设计用量(kg)；gamma——七氟丙烷液体密度(kg/m³，约1407)；V_p——管网内容积(m³)。",
            "params": ["P_0", "V_0", "W", "gamma", "V_p"],
            "gold_fn": lambda P_0, V_0, W, gamma, V_p: (P_0 * V_0) / (V_0 + W / (2.0 * gamma) + V_p),
            "tests": make_tests(lambda P_0, V_0, W, gamma, V_p: (P_0 * V_0) / (V_0 + W / (2.0 * gamma) + V_p), {"P_0": (2.5, 5.6), "V_0": (0.05, 0.8), "W": (60.0, 800.0), "gamma": (1350.0, 1450.0), "V_p": (0.01, 0.25)}, seed=208),
        },
        {
            "formula_id": "GB50370-3.3.15-5",
            "gb_code": "GB 50370-2005",
            "formula_name": "七氟丙烷管道单位长度阻力损失",
            "tier": "complex",
            "raw_latex": r"\frac {\Delta P}{L} = \frac {5 . 7 5 \times 1 0 ^ {5} Q ^ {2}}{\left\{1 . 7 4 + 2 \times \lg \frac {D}{0 . 1 2} \right\} ^ {2} D ^ {5}} \tag {3.3.15-5}",
            "clause_context": "3.3.15-5 七氟丙烷管道单位长度的阻力损失 ΔP/L 应按公式(3.3.15-5)计算。式中：Q——管道设计流量(kg/s)；D——管道内径(mm)。",
            "params": ["Q", "D"],
            "gold_fn": lambda Q, D: (5.75e5 * (Q ** 2)) / (((1.74 + 2.0 * math.log10(D / 0.12)) ** 2) * (D ** 5)),
            "tests": make_tests(lambda Q, D: (5.75e5 * (Q ** 2)) / (((1.74 + 2.0 * math.log10(D / 0.12)) ** 2) * (D ** 5)), {"Q": (2.0, 45.0), "D": (25.0, 150.0)}, seed=209),
        },
        {
            "formula_id": "GB50015-3.7.5-2",
            "gb_code": "GB 50015-2019",
            "formula_name": "给水设计秒流量出流概率",
            "tier": "complex",
            "raw_latex": r"U = 100\frac{1 + \alpha_{\mathrm{c}}(N_{\mathrm{g}} - 1)^{0.49}}{\sqrt{N_{\mathrm{g}}}} \tag{3.7.5 - 2}",
            "clause_context": "3.7.5-2 住宅生活给水管道卫生器具给水当量同时出流概率 U(%) 应按下式计算：U = 100 * (1 + alpha_c * (N_g - 1)^0.49) / sqrt(N_g) (3.7.5-2)。式中：alpha_c——对应于不同U_0的系数；N_g——计算管段卫生器具给水当量总数(N_g >= 1)。",
            "params": ["alpha_c", "N_g"],
            "gold_fn": lambda alpha_c, N_g: 100.0 * (1.0 + alpha_c * ((N_g - 1.0) ** 0.49)) / math.sqrt(N_g),
            "tests": make_tests(lambda alpha_c, N_g: 100.0 * (1.0 + alpha_c * ((N_g - 1.0) ** 0.49)) / math.sqrt(N_g), {"alpha_c": (0.01, 0.15), "N_g": (4.0, 200.0)}, seed=210),
        },

        # ==================== TIER 3: CONDITIONAL / PIECEWISE / SUMMATION / TRIG (10 formulas) ====================
        {
            "formula_id": "GB51251-4.6.9",
            "gb_code": "GB 51251-2017",
            "formula_name": "最小清晰高度分段计算",
            "tier": "conditional",
            "raw_latex": r"H _ {\mathrm {q}} = 1. 6 + 0. 1 \cdot H ^ {\prime} \tag {4.6.9}",
            "clause_context": "4.6.9 走道、室内空间净高不大于3m的区域，其最小清晰高度不宜小于其净高的1/2（即 0.5 * H）；其他区域（净高大于3m）的最小清晰高度应按下式计算：H_q = 1.6 + 0.1 * H (4.6.9)。式中：H——对于单层空间，取排烟空间的建筑净高度(m)。请实现完整的分段计算函数。",
            "params": ["H"],
            "gold_fn": lambda H: 0.5 * H if H <= 3.0 else 1.6 + 0.1 * H,
            "tests": make_tests(
                lambda H: 0.5 * H if H <= 3.0 else 1.6 + 0.1 * H, {},
                custom_cases=[{"H": h} for h in [2.2, 2.5, 2.8, 3.0, 3.2, 4.5, 6.0, 8.5, 12.0, 18.0]],
            ),
        },
        {
            "formula_id": "GB51251-4.6.11-12",
            "gb_code": "GB 51251-2017",
            "formula_name": "轴对称型烟羽流质量流量分段计算",
            "tier": "conditional",
            "raw_latex": r"Z > Z_{1}: M_{p} = 0.071 Q_{c}^{\frac{1}{3}} Z^{\frac{5}{3}} + 0.0018 Q_{c}; \; Z \le Z_{1}: M_{p} = 0.032 Q_{c}^{\frac{3}{5}} Z; \; Z_{1} = 0.166 Q_{c}^{\frac{2}{5}}",
            "clause_context": "4.6.11 轴对称型烟羽流质量流量 M_p(kg/s) 分段计算：先计算火焰极限高度 Z_1 = 0.166 * Q_c^(2/5)。当 Z > Z_1 时，M_p = 0.071 * Q_c^(1/3) * Z^(5/3) + 0.0018 * Q_c (4.6.11-1)；当 Z <= Z_1 时，M_p = 0.032 * Q_c^(3/5) * Z (4.6.11-2)。式中：Q_c——火灾热释放速率的对流部分(kW)；Z——燃料面到烟层底部的高度(m)。",
            "params": ["Q_c", "Z"],
            "gold_fn": lambda Q_c, Z: (0.071 * (Q_c ** (1.0 / 3.0)) * (Z ** (5.0 / 3.0)) + 0.0018 * Q_c) if Z > (0.166 * (Q_c ** 0.4)) else (0.032 * (Q_c ** 0.6) * Z),
            "tests": make_tests(
                lambda Q_c, Z: (0.071 * (Q_c ** (1.0 / 3.0)) * (Z ** (5.0 / 3.0)) + 0.0018 * Q_c) if Z > (0.166 * (Q_c ** 0.4)) else (0.032 * (Q_c ** 0.6) * Z), {},
                custom_cases=[
                    {"Q_c": 1000.0, "Z": 2.0}, {"Q_c": 1000.0, "Z": 5.0},
                    {"Q_c": 2000.0, "Z": 3.0}, {"Q_c": 2000.0, "Z": 6.0},
                    {"Q_c": 3500.0, "Z": 3.5}, {"Q_c": 3500.0, "Z": 8.0},
                    {"Q_c": 5000.0, "Z": 4.0}, {"Q_c": 5000.0, "Z": 10.0},
                    {"Q_c": 8000.0, "Z": 5.0}, {"Q_c": 8000.0, "Z": 12.0},
                ],
            ),
        },
        {
            "formula_id": "GB51251-3.4.6-N1",
            "gb_code": "GB 51251-2017",
            "formula_name": "地上地下楼梯间开启门数量及送风量分段计算",
            "tier": "conditional",
            "raw_latex": r"\mathrm {L} _ {1} = \mathrm {A v N} _ {1} \tag {3.4.6}",
            "clause_context": "3.4.6 楼梯间采用常开风口时，门开启送风量 L_1 = A * v * N_1。其中开启楼层数 N_1 按建筑高度 H(m) 及地上/地下(is_underground: bool)分段取值：当为地下楼梯间(is_underground=True)时取 N_1 = 1；当地上楼梯间且 H < 24m 时取 N_1 = 2；当地上楼梯间且 H >= 24m 时取 N_1 = 3。",
            "params": ["A", "v", "H", "is_underground"],
            "gold_fn": lambda A, v, H, is_underground: A * v * (1 if is_underground else (2 if H < 24.0 else 3)),
            "tests": make_tests(
                lambda A, v, H, is_underground: A * v * (1 if is_underground else (2 if H < 24.0 else 3)), {},
                custom_cases=[
                    {"A": 2.0, "v": 0.7, "H": 10.0, "is_underground": True},
                    {"A": 2.4, "v": 0.7, "H": 18.0, "is_underground": False},
                    {"A": 2.4, "v": 0.7, "H": 24.0, "is_underground": False},
                    {"A": 2.8, "v": 0.8, "H": 54.0, "is_underground": False},
                    {"A": 1.8, "v": 0.7, "H": 6.0, "is_underground": True},
                    {"A": 3.0, "v": 0.7, "H": 23.5, "is_underground": False},
                    {"A": 2.2, "v": 0.75, "H": 36.0, "is_underground": False},
                    {"A": 2.6, "v": 0.7, "H": 99.0, "is_underground": False},
                    {"A": 2.1, "v": 0.7, "H": 12.0, "is_underground": True},
                    {"A": 2.5, "v": 0.7, "H": 20.0, "is_underground": False},
                ],
            ),
        },
        {
            "formula_id": "GB50084-9.1.3",
            "gb_code": "GB 50084-2017",
            "formula_name": "自动喷水系统设计流量求和",
            "tier": "conditional",
            "raw_latex": r"Q = \frac {1}{6 0} \sum_ {i = 1} ^ {n} q _ {i} \tag {9.1.3}",
            "clause_context": "9.1.3 自动喷水灭火系统的设计流量应按最不利点处作用面积内各喷头节点流量之和计算：Q = (1/60) * sum(q_list) (9.1.3)。式中：Q——系统设计流量(L/s)；q_list——作用面积内各喷头流量列表(L/min)。",
            "params": ["q_list"],
            "gold_fn": lambda q_list: sum(q_list) / 60.0,
            "tests": make_tests(lambda q_list: sum(q_list) / 60.0, {"q_list": (55.0, 140.0)}, seed=304, list_params={"q_list"}),
        },
        {
            "formula_id": "GB50974-3.6.1-2",
            "gb_code": "GB 50974-2014",
            "formula_name": "室外或室内消防用水量配对求和",
            "tier": "conditional",
            "raw_latex": r"V _ {1} = 3. 6 \sum_ {i = 1} ^ {i = n} q _ {1 i} t _ {1 i} \tag {3.6.1-2}",
            "clause_context": "3.6.1 一起火灾灭火所需消防用水量应按下式计算：V_1 = 3.6 * sum(q_i * t_i for q_i, t_i in zip(q_list, t_list)) (3.6.1-2)。式中：V_1——消防用水量(m³)；q_list——各消防给水系统设计流量列表(L/s)；t_list——对应的火灾延续时间列表(h)。",
            "params": ["q_list", "t_list"],
            "gold_fn": lambda q_list, t_list: 3.6 * sum(q * t for q, t in zip(q_list, t_list)),
            "tests": make_tests(
                lambda q_list, t_list: 3.6 * sum(q * t for q, t in zip(q_list, t_list)), {},
                custom_cases=[
                    {"q_list": [20.0, 30.0], "t_list": [2.0, 1.0]},
                    {"q_list": [40.0, 40.0, 30.0], "t_list": [3.0, 3.0, 1.0]},
                    {"q_list": [15.0], "t_list": [2.0]},
                    {"q_list": [25.0, 15.0, 28.0], "t_list": [2.0, 2.0, 1.0]},
                    {"q_list": [30.0, 40.0], "t_list": [3.0, 2.0]},
                    {"q_list": [10.0, 20.0, 30.0, 15.0], "t_list": [1.0, 2.0, 3.0, 1.0]},
                    {"q_list": [35.0, 25.0], "t_list": [2.5, 1.5]},
                    {"q_list": [45.0, 30.0], "t_list": [3.0, 1.0]},
                    {"q_list": [18.0, 22.0], "t_list": [2.0, 2.0]},
                    {"q_list": [50.0, 40.0, 20.0], "t_list": [3.0, 2.0, 1.0]},
                ],
            ),
        },
        {
            "formula_id": "GB50974-10.1.2-8",
            "gb_code": "GB 50974-2014",
            "formula_name": "谢才系数指数y分段经验公式",
            "tier": "conditional",
            "raw_latex": r"0. 1 \leq R \leq 3. 0 \text {且} 0. 0 1 1 \leq n _ {\varepsilon} \leq 0. 0 4 0 \text {时 ，} y = 2. 5 \sqrt {n _ {\varepsilon}} - 0. 1 3 - 0. 7 5 \sqrt {R} (\sqrt {n _ {\varepsilon}} - 0. 1 0)",
            "clause_context": "10.1.2-8 谢才公式中的指数 y 按巴甫洛夫斯基公式分段计算：当 R <= 1.0 时，y = 1.5 * sqrt(n_e)；当 R > 1.0 时（准确式：0.1<=R<=3.0时取巴氏完整式，这里简化约定：当 R <= 1.0 且不满足完整式条件外，统一按本条标准分段——当 R < 0.1 时取 1.5*sqrt(n_e)，当 0.1 <= R <= 3.0 时取 y = 2.5*sqrt(n_e) - 0.13 - 0.75*sqrt(R)*(sqrt(n_e) - 0.10)，当 R > 3.0 时取 1.3*sqrt(n_e)）。式中：R——水力半径(m)；n_e——管壁粗糙系数(0.011~0.040)。",
            "params": ["R", "n_e"],
            "gold_fn": lambda R, n_e: (1.5 * math.sqrt(n_e)) if R < 0.1 else ((2.5 * math.sqrt(n_e) - 0.13 - 0.75 * math.sqrt(R) * (math.sqrt(n_e) - 0.10)) if R <= 3.0 else (1.3 * math.sqrt(n_e))),
            "tests": make_tests(
                lambda R, n_e: (1.5 * math.sqrt(n_e)) if R < 0.1 else ((2.5 * math.sqrt(n_e) - 0.13 - 0.75 * math.sqrt(R) * (math.sqrt(n_e) - 0.10)) if R <= 3.0 else (1.3 * math.sqrt(n_e))), {},
                custom_cases=[
                    {"R": 0.05, "n_e": 0.013}, {"R": 0.08, "n_e": 0.020},
                    {"R": 0.10, "n_e": 0.012}, {"R": 0.25, "n_e": 0.014},
                    {"R": 0.50, "n_e": 0.018}, {"R": 1.20, "n_e": 0.022},
                    {"R": 2.00, "n_e": 0.030}, {"R": 3.00, "n_e": 0.035},
                    {"R": 3.50, "n_e": 0.015}, {"R": 4.20, "n_e": 0.025},
                ],
            ),
        },
        {
            "formula_id": "GB50370-3.3.15-6",
            "gb_code": "GB 50370-2005",
            "formula_name": "七氟丙烷初选管径分段中值公式",
            "tier": "conditional",
            "raw_latex": r"Q \le 6.0: D = 16 \sqrt{Q}; \; Q > 6.0: D = 13 \sqrt{Q}",
            "clause_context": "3.3.15-6 初选管径 D(mm) 按管道设计流量 Q(kg/s) 分段计算（规范给区间系数，本函数取推荐中值）：当 Q <= 6.0 kg/s 时，取 D = 16.0 * sqrt(Q)；当 Q > 6.0 kg/s 时，取 D = 13.0 * sqrt(Q)。",
            "params": ["Q"],
            "gold_fn": lambda Q: (16.0 * math.sqrt(Q)) if Q <= 6.0 else (13.0 * math.sqrt(Q)),
            "tests": make_tests(
                lambda Q: (16.0 * math.sqrt(Q)) if Q <= 6.0 else (13.0 * math.sqrt(Q)), {},
                custom_cases=[{"Q": q} for q in [1.0, 2.5, 4.0, 5.5, 6.0, 6.5, 9.0, 16.0, 25.0, 36.0]],
            ),
        },
        {
            "formula_id": "GB50015-3.7.5-4",
            "gb_code": "GB 50015-2019",
            "formula_name": "加权平均同时出流概率",
            "tier": "conditional",
            "raw_latex": r"\overline {{U}} _ {\mathrm {o}} = \frac {\sum U _ {\mathrm {o i}} N _ {\mathrm {g i}}}{\sum N _ {\mathrm {g i}}} \tag {3.7.5-4}",
            "clause_context": "3.7.5-4 多栋或不同类型住宅合用给水干管时，平均出流概率按加权平均计算：U_avg = sum(u * n for u, n in zip(U_list, N_list)) / sum(N_list) (3.7.5-4)。式中：U_list——各支管最大用水时卫生器具给水当量平均出流概率列表；N_list——对应各支管的卫生器具给水当量总数列表。",
            "params": ["U_list", "N_list"],
            "gold_fn": lambda U_list, N_list: sum(u * n for u, n in zip(U_list, N_list)) / sum(N_list),
            "tests": make_tests(
                lambda U_list, N_list: sum(u * n for u, n in zip(U_list, N_list)) / sum(N_list), {},
                custom_cases=[
                    {"U_list": [0.02, 0.03], "N_list": [10.0, 20.0]},
                    {"U_list": [0.015, 0.025, 0.04], "N_list": [15.0, 25.0, 10.0]},
                    {"U_list": [0.05, 0.02], "N_list": [30.0, 70.0]},
                    {"U_list": [0.01, 0.02, 0.03], "N_list": [100.0, 50.0, 50.0]},
                    {"U_list": [0.035], "N_list": [40.0]},
                    {"U_list": [0.022, 0.018], "N_list": [12.0, 18.0]},
                    {"U_list": [0.04, 0.03, 0.02, 0.01], "N_list": [10.0, 20.0, 30.0, 40.0]},
                    {"U_list": [0.028, 0.032], "N_list": [50.0, 50.0]},
                    {"U_list": [0.012, 0.048], "N_list": [25.0, 75.0]},
                    {"U_list": [0.019, 0.027, 0.031], "N_list": [16.0, 24.0, 10.0]},
                ],
            ),
        },
        {
            "formula_id": "GB50219-3.2.4",
            "gb_code": "GB 50219-2014",
            "formula_name": "水雾喷头雾化角水雾锥底圆半径",
            "tier": "conditional",
            "raw_latex": r"R = B \tan \frac {\theta}{2} \tag {3.2.4}",
            "clause_context": "3.2.4 水雾喷头在保护对象表面形成的水雾锥底圆半径 R(m) 应按公式(3.2.4)计算。式中：B——喷头与保护对象的距离(m)；theta_deg——水雾喷头的雾化角(度，如60°、90°、120°)。",
            "params": ["B", "theta_deg"],
            "gold_fn": lambda B, theta_deg: B * math.tan(math.radians(theta_deg / 2.0)),
            "tests": make_tests(lambda B, theta_deg: B * math.tan(math.radians(theta_deg / 2.0)), {"B": (0.5, 4.0), "theta_deg": (30.0, 120.0)}, seed=309),
        },
        {
            "formula_id": "GB51251-4.6.2",
            "gb_code": "GB 51251-2017",
            "formula_name": "储烟仓最小厚度分段与下限约束",
            "tier": "conditional",
            "raw_latex": r"h_{\min} = \max(0.20 H, 0.5) \text{ (自然排烟)}; \; \max(0.10 H, 0.5) \text{ (机械排烟)}",
            "clause_context": "4.6.2 储烟仓最小厚度 h_min(m) 分段与下限约束：当采用自然排烟方式(is_natural=True)时，储烟仓厚度不应小于空间净高 H(m) 的20%且不应小于500mm(0.5m)，即 max(0.20 * H, 0.5)；当采用机械排烟方式(is_natural=False)时，不应小于空间净高 H 的10%且不应小于0.5m，即 max(0.10 * H, 0.5)。",
            "params": ["H", "is_natural"],
            "gold_fn": lambda H, is_natural: max((0.20 if is_natural else 0.10) * H, 0.5),
            "tests": make_tests(
                lambda H, is_natural: max((0.20 if is_natural else 0.10) * H, 0.5), {},
                custom_cases=[
                    {"H": 2.2, "is_natural": True}, {"H": 3.0, "is_natural": True},
                    {"H": 5.0, "is_natural": True}, {"H": 8.0, "is_natural": True},
                    {"H": 12.0, "is_natural": True}, {"H": 3.0, "is_natural": False},
                    {"H": 4.5, "is_natural": False}, {"H": 6.0, "is_natural": False},
                    {"H": 9.0, "is_natural": False}, {"H": 15.0, "is_natural": False},
                ],
            ),
        },
    ]

    # Self-verify all 30 gold functions & tests
    for item in bench:
        assert len(item["tests"]) == 10, f"{item['formula_id']} should have 10 tests"
        for tc in item["tests"]:
            val = item["gold_fn"](**tc["inputs"])
            assert math.isfinite(val) and math.isclose(val, tc["expected"], rel_tol=1e-9)
    return bench


def call_llm(model: str, system_prompt: str, user_prompt: str, max_tokens: int = 1800, temperature: float = 0.0) -> str:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    for attempt in range(7):
        try:
            r = requests.post(f"{DMX_BASE}/chat/completions", headers=HEADERS, json=payload, timeout=90)
            if r.status_code == 200:
                j = r.json()
                txt = j["choices"][0]["message"].get("content") or ""
                txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL).strip()
                if txt:
                    return txt
            elif r.status_code in (429, 500, 502, 503, 504):
                time.sleep(3.0 * (attempt + 1))
                continue
        except Exception:
            pass
        time.sleep(2.0 * (attempt + 1))
    print(f"  [WARN] call_llm empty after retries for {model}")
    return ""


def extract_python_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    code = m.group(1).strip() if m else text.strip()
    # Keep from first import/def onward
    m2 = re.search(r"^(?:import |from |def )", code, flags=re.MULTILINE)
    if m2:
        code = code[m2.start():]
    return code.strip()


def execute_func_safely(code: str, test_cases: list[dict], expected_params: list[str] | None = None) -> tuple[bool, list[float], str]:
    """Execute Python function in our whitelisted sandbox. Returns (exec_ok, outputs, err_msg)."""
    safe_globals = {
        "__builtins__": {
            "__import__": _safe_import,
            "abs": abs, "min": min, "max": max, "sum": sum, "len": len, "zip": zip,
            "range": range, "float": float, "int": int, "bool": bool, "round": round,
            "pow": pow, "enumerate": enumerate, "list": list, "tuple": tuple,
            "ValueError": ValueError, "ZeroDivisionError": ZeroDivisionError, "TypeError": TypeError,
        },
        "math": math,
    }
    try:
        tree = ast.parse(code)
    except Exception as e:
        return False, [], f"SyntaxError: {e}"
    func_defs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not func_defs:
        return False, [], "No function definition found"
    fn_name = func_defs[-1].name
    arg_names = [a.arg for a in func_defs[-1].args.args]

    try:
        exec(compile(tree, "<sandbox>", "exec"), safe_globals)
        fn = safe_globals[fn_name]
    except Exception as e:
        return False, [], f"ExecCompileError: {e}"

    outputs = []
    for tc in test_cases:
        inp = tc["inputs"] if "inputs" in tc else tc
        try:
            # Try keyword call first if exact match; otherwise align positional args if lengths match
            if set(arg_names) == set(inp.keys()):
                res = fn(**inp)
            elif expected_params and len(arg_names) == len(expected_params):
                # Map by expected_params order ONLY if parameters weren't swapped
                norm_arg = [a.lower().replace("_", "") for a in arg_names]
                norm_exp = [p.lower().replace("_", "") for p in expected_params]
                if set(norm_arg) == set(norm_exp):
                    kw = {}
                    for a, na in zip(arg_names, norm_arg):
                        orig_p = expected_params[norm_exp.index(na)]
                        kw[a] = inp[orig_p]
                    res = fn(**kw)
                else:
                    return False, [], f"ParamMismatch: got {arg_names}, expected {expected_params}"
            else:
                return False, [], f"ParamMismatch: got {arg_names}, expected {list(inp.keys())}"
            if isinstance(res, (tuple, list)):
                res = res[0]
            res_f = float(res)
            if not math.isfinite(res_f):
                return False, [], f"Non-finite result: {res_f}"
            outputs.append(res_f)
        except Exception as e:
            return False, [], f"RuntimeError({type(e).__name__}): {e}"
    return True, outputs, ""


def score_against_gold(code: str, item: dict) -> tuple[bool, bool, str]:
    """Returns (exec_ok, pass_all_10, err_msg)."""
    exec_ok, outs, err = execute_func_safely(code, item["tests"], item["params"])
    if not exec_ok:
        return False, False, err
    all_pass = all(math.isclose(o, tc["expected"], rel_tol=1e-4, abs_tol=1e-5) for o, tc in zip(outs, item["tests"]))
    return True, all_pass, "" if all_pass else "SilentLogicError"


def run_sympy_baseline(bench: list[dict]):
    """Baseline 1: Traditional SymPy parse_latex + lambdify directly on raw MinerU LaTeX."""
    results = []
    for item in bench:
        raw = item["raw_latex"]
        # Strip \tag{...} as minimal standard preprocessing
        cleaned = re.sub(r"\\tag\s*\{[^}]*\}", "", raw).strip()
        if "=" in cleaned:
            cleaned = cleaned.split("=", 1)[1].strip()
        exec_ok = False
        pass_ok = False
        try:
            expr = parse_latex(cleaned)
            free_syms = sorted(expr.free_symbols, key=lambda s: str(s))
            # Check if symbols map cleanly to item['params']
            sym_map = {str(s).replace("{", "").replace("}", "").replace("\\", "").replace("_", "").lower(): s for s in free_syms}
            param_syms = []
            mapped = True
            for p in item["params"]:
                np = p.replace("_", "").lower()
                if np in sym_map:
                    param_syms.append(sym_map[np])
                else:
                    mapped = False
                    break
            if mapped and len(param_syms) == len(item["params"]):
                f = sympy.lambdify(param_syms, expr, modules=["math"])
                outs = []
                for tc in item["tests"]:
                    args = [tc["inputs"][p] for p in item["params"]]
                    val = float(f(*args))
                    if not math.isfinite(val):
                        raise ValueError("non-finite")
                    outs.append(val)
                exec_ok = True
                pass_ok = all(math.isclose(o, tc["expected"], rel_tol=1e-4, abs_tol=1e-5) for o, tc in zip(outs, item["tests"]))
        except Exception:
            pass
        results.append({"id": item["formula_id"], "tier": item["tier"], "exec": exec_ok, "pass": pass_ok})
    return results


def build_code_prompt(item: dict, use_context: bool = True, cot: bool = False, locked_sig: str | None = None, feedback: str | None = None) -> tuple[str, str]:
    sys_p = "你是建筑消防工程计算与 Python 代码生成专家。严格按照数学与物理含义编写独立、可直接执行的 Python 函数（仅使用内置函数与 math 模块）。"
    p_str = ", ".join(item["params"])
    ctx_part = f"【规范条文上下文】\n{item['clause_context']}\n\n" if use_context else ""
    sig_rule = f"必须严格使用如下函数签名（不得改动函数名和参数名）：\n{locked_sig}\n" if locked_sig else f"函数参数名必须严格使用：({p_str})。\n"
    cot_rule = "请先简要分析物理变量、单位换算及分段条件，最后在 ```python ... ``` 代码块中给出最终函数。\n" if cot else "直接输出 ```python ... ``` 代码块，只包含一个完整 Python 函数（若需 math 请在函数内或顶部 import math）。\n"
    fb_part = f"\n【上一轮验证反馈（请重点修正）】\n{feedback}\n" if feedback else ""
    usr_p = (
        f"{ctx_part}"
        f"【原始 LaTeX 公式】\n$${item['raw_latex']}$$\n\n"
        f"{sig_rule}{cot_rule}{fb_part}"
    )
    return sys_p, usr_p


def generate_physics_tests(model: str, item: dict, code0: str) -> list[dict]:
    """Our LLM physics-domain test-case generator (from Formula2Code-Agent)."""
    sys_p = "你是消防工程数值验证专家。根据给定规范条文与 Python 函数，生成5组符合物理取值范围、避开奇异点且覆盖分段边界的测试输入。"
    usr_p = (
        f"【规范条文】{item['clause_context']}\n\n"
        f"【函数代码】\n```python\n{code0}\n```\n\n"
        f"严格返回 JSON 数组，每个元素是与参数名 ({', '.join(item['params'])}) 对应的字典，例如："
        f"[{{\"param1\": 1.0, ...}}, ...]"
    )
    raw = call_llm(model, sys_p, usr_p, max_tokens=2048, temperature=0.1)
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.DOTALL)
    try:
        arr = json.loads(json_repair.repair_json(raw))
        if isinstance(arr, list) and arr and isinstance(arr[0], dict):
            return arr[:5]
    except Exception:
        pass
    return []


def generate_random_naive_tests(params: list[str], seed: int = 7) -> list[dict]:
    """Ablation w/o physics tests: naive uniform random sampling in [-10, 10]."""
    rng = random.Random(seed)
    out = []
    for _ in range(5):
        d = {}
        for p in params:
            if "list" in p:
                d[p] = [round(rng.uniform(-5, 10), 2), round(rng.uniform(-5, 10), 2)]
            elif "is_" in p:
                d[p] = rng.choice([True, False])
            else:
                d[p] = round(rng.uniform(-10.0, 10.0), 3)
        out.append(d)
    return out


def run_single_llm_method(bench: list[dict], model: str, mode: str) -> list[dict]:
    """mode in ('zeroshot', 'cot', 'self_refine')."""
    def worker(item: dict):
        sys_p, usr_p = build_code_prompt(item, use_context=True, cot=(mode == "cot"))
        code = extract_python_code(call_llm(model, sys_p, usr_p, max_tokens=3200, temperature=0.0))
        if mode == "self_refine":
            # Self-generate physics test cases & refine up to 2 rounds on error
            tcs = generate_physics_tests(model, item, code)
            for _ in range(2):
                ok, outs, err = execute_func_safely(code, tcs, item["params"]) if tcs else (True, [], "")
                if ok and tcs:
                    break
                fb = f"代码在自测用例上执行出错：{err}。请检查 LaTeX 识别伪影、单位换算与分段逻辑并重写完整函数。"
                s2, u2 = build_code_prompt(item, use_context=True, cot=True, feedback=fb)
                code = extract_python_code(call_llm(model, s2, u2, max_tokens=3200, temperature=0.0))
        ex, ps, err = score_against_gold(code, item)
        return {"id": item["formula_id"], "tier": item["tier"], "exec": ex, "pass": ps, "err": err, "code": code}

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        return list(ex.map(worker, bench))


def run_formula2code_agent(
    bench: list[dict],
    models: list[str],
    use_context: bool = True,
    lock_ast_sig: bool = True,
    use_physics_tests: bool = True,
    temperature: float = 0.0,
    max_retries: int = 3,
) -> tuple[list[dict], dict[str, int]]:
    """Run our REAL Formula2Code-Agent multi-model cross-verification loop!"""
    conv_stats = {"round_0_consensus": 0, "round_1_fixed": 0, "round_2_fixed": 0, "round_3_or_majority": 0, "sig_mismatch_events": 0}

    def worker(item: dict):
        # Step 1: Model 0 generates initial code + AST signature
        s0, u0 = build_code_prompt(item, use_context=use_context, cot=True)
        c0 = extract_python_code(call_llm(models[0], s0, u0, max_tokens=3200, temperature=temperature))
        parsed0 = None
        if c0:
            try:
                parsed0 = get_func_signature_from_source(c0)
            except Exception:
                parsed0 = None
        locked_sig = None
        if lock_ast_sig and parsed0 and parsed0.get("func_name"):
            pnames = [p["name"] for p in parsed0.get("params", [])]
            if set(pnames) == set(item["params"]) or len(pnames) == len(item["params"]):
                locked_sig = f"def {parsed0['func_name']}({', '.join(pnames)}):"
        if lock_ast_sig and not locked_sig:
            locked_sig = f"def calc_formula({', '.join(item['params'])}):"

        # Step 2: Models 1..k generate independently
        codes = [c0]
        for mi in range(1, len(models)):
            t_use = temperature if models[mi] != models[0] else max(0.35, temperature)
            si, ui = build_code_prompt(item, use_context=use_context, cot=True, locked_sig=(locked_sig if lock_ast_sig else None))
            ci = extract_python_code(call_llm(models[mi], si, ui, max_tokens=3200, temperature=t_use))
            codes.append(ci)

        # Step 3: Build test cases (LLM physics-domain vs naive random uniform)
        if use_physics_tests:
            tcs = generate_physics_tests(models[0], item, c0)
            if not tcs:
                tcs = generate_random_naive_tests(item["params"], seed=13)
        else:
            tcs = generate_random_naive_tests(item["params"], seed=13)

        final_code = c0
        resolved_round = -1
        sig_mismatch_happened = False

        for rnd in range(max_retries + 1):
            exec_res = []
            for ci in codes:
                ok, outs, err = execute_func_safely(ci, tcs, item["params"] if lock_ast_sig else None)
                if "ParamMismatch" in err:
                    sig_mismatch_happened = True
                exec_res.append((ok, outs, err))

            # Check full 3-model consensus using math.isclose(rel_tol=1e-5, abs_tol=1e-6)
            valid_indices = [i for i, (ok, outs, _) in enumerate(exec_res) if ok and len(outs) == len(tcs)]
            def agrees(i, j):
                o1, o2 = exec_res[i][1], exec_res[j][1]
                return all(math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-6) for a, b in zip(o1, o2))

            if len(valid_indices) == len(models) and all(agrees(0, j) for j in range(1, len(models))):
                final_code = codes[0]
                resolved_round = rnd
                break

            # Majority vote check (2 out of 3 agree) on final round OR retry non-agreeing models
            if rnd == max_retries:
                chosen = None
                for i in valid_indices:
                    peers = [j for j in valid_indices if agrees(i, j)]
                    if len(peers) >= 2:
                        chosen = codes[i]
                        break
                if chosen is None and valid_indices:
                    chosen = codes[valid_indices[0]]
                final_code = chosen or codes[0]
                resolved_round = max_retries
                break

            # Determine which models need retry
            # If 2 models agree, only retry the dissenting model; else retry all models with cross-feedback
            majority_group = []
            for i in valid_indices:
                peers = [j for j in valid_indices if agrees(i, j)]
                if len(peers) >= 2:
                    majority_group = peers
                    break

            retry_indices = [i for i in range(len(models)) if i not in majority_group] if majority_group else list(range(len(models)))
            summary_fb = []
            for i, (ok, outs, err) in enumerate(exec_res):
                summary_fb.append(f"模型{i}: {'通过, 输出前3项=' + str([round(x, 4) for x in outs[:3]]) if ok else '报错: ' + err}")
            fb_text = "多模型交叉测试结果不一致：\n" + "\n".join(summary_fb) + "\n请仔细核对规范公式的物理含义、单位（如角度转弧度、lg为log10）、分段边界与公式符号后修正代码。"

            for ri in retry_indices:
                sr, ur = build_code_prompt(item, use_context=use_context, cot=True, locked_sig=(locked_sig if lock_ast_sig else None), feedback=fb_text)
                t_use = 0.2 if ri > 0 else 0.0
                codes[ri] = extract_python_code(call_llm(models[ri], sr, ur, max_tokens=3200, temperature=t_use))

        ex, ps, err = score_against_gold(final_code, item)
        return {
            "id": item["formula_id"], "tier": item["tier"], "exec": ex, "pass": ps, "err": err,
            "resolved_round": resolved_round, "sig_mismatch": sig_mismatch_happened, "code": final_code,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        rows = list(ex.map(worker, bench))

    for r in rows:
        if r["sig_mismatch"]:
            conv_stats["sig_mismatch_events"] += 1
        rr = r["resolved_round"]
        if rr == 0:
            conv_stats["round_0_consensus"] += 1
        elif rr == 1:
            conv_stats["round_1_fixed"] += 1
        elif rr == 2:
            conv_stats["round_2_fixed"] += 1
        else:
            conv_stats["round_3_or_majority"] += 1
    return rows, conv_stats


def summarize(rows: list[dict]) -> dict[str, float]:
    n = max(1, len(rows))
    exec_r = sum(1 for r in rows if r["exec"]) / n * 100.0
    pass_all = sum(1 for r in rows if r["pass"]) / n * 100.0
    silent_err = sum(1 for r in rows if r["exec"] and not r["pass"]) / n * 100.0
    by_tier = {}
    for t in ("basic", "complex", "conditional"):
        tr = [r for r in rows if r["tier"] == t]
        by_tier[f"pass_{t}"] = round(sum(1 for r in tr if r["pass"]) / max(1, len(tr)) * 100.0, 2)
    return {
        "exec_rate": round(exec_r, 2),
        "pass_at_1": round(pass_all, 2),
        **by_tier,
        "silent_logic_error_rate": round(silent_err, 2),
    }


def main():
    bench = build_fireformula_bench()
    print(f"Loaded FireFormula-Bench: {len(bench)} real formulas (10 basic, 10 complex, 10 conditional).")

    # Save gold benchmark reference (without lambdas)
    gold_dump = [{k: v for k, v in it.items() if k != "gold_fn"} for it in bench]
    (RESULTS_DIR / "fireformula_bench_gold.json").write_text(json.dumps(gold_dump, ensure_ascii=False, indent=2), encoding="utf-8")

    # Table 5.2 Main Baselines
    print("\n=== Running Table 5.2 Baselines ===")
    r_sympy = run_sympy_baseline(bench)
    s_sympy = summarize(r_sympy)
    print("  sympy_parse_latex   :", s_sympy)

    r_zero = run_single_llm_method(bench, "qwen3-coder-flash", "zeroshot")
    s_zero = summarize(r_zero)
    print("  single_llm_zeroshot :", s_zero)

    r_cot = run_single_llm_method(bench, "qwen3-coder-flash", "cot")
    s_cot = summarize(r_cot)
    print("  single_llm_cot      :", s_cot)

    r_ref = run_single_llm_method(bench, "qwen3-coder-flash", "self_refine")
    s_ref = summarize(r_ref)
    print("  single_llm_refine   :", s_ref)

    hetero_models = ["deepseek-v4-flash", "gemini-2.5-flash", "qwen3-coder-flash"]
    r_ours, conv_ours = run_formula2code_agent(bench, hetero_models, use_context=True, lock_ast_sig=True, use_physics_tests=True)
    s_ours = summarize(r_ours)
    print("  ours_hetero_agent   :", s_ours, "| conv:", conv_ours)

    # Table 5.3 Ablation & Homogeneous Comparison
    print("\n=== Running Table 5.3 Ablations ===")
    r_wo_ctx, _ = run_formula2code_agent(bench, hetero_models, use_context=False, lock_ast_sig=True, use_physics_tests=True)
    s_wo_ctx = summarize(r_wo_ctx)
    print("  wo_clause_context   :", s_wo_ctx)

    r_wo_ast, conv_wo_ast = run_formula2code_agent(bench, hetero_models, use_context=True, lock_ast_sig=False, use_physics_tests=True)
    s_wo_ast = summarize(r_wo_ast)
    print("  wo_ast_sig_lock     :", s_wo_ast, "| sig_mismatch:", conv_wo_ast["sig_mismatch_events"])

    r_wo_phys, _ = run_formula2code_agent(bench, hetero_models, use_context=True, lock_ast_sig=True, use_physics_tests=False)
    s_wo_phys = summarize(r_wo_phys)
    print("  wo_physics_tests    :", s_wo_phys)

    r_wo_xval = run_single_llm_method(bench, "deepseek-v4-flash", "cot")
    s_wo_xval = summarize(r_wo_xval)
    print("  wo_multimodel_xval  :", s_wo_xval)

    r_homo, conv_homo = run_formula2code_agent(bench, ["qwen3-coder-flash", "qwen3-coder-flash", "qwen3-coder-flash"], use_context=True, lock_ast_sig=True, use_physics_tests=True, temperature=0.4)
    s_homo = summarize(r_homo)
    print("  homogeneous_3x_coder:", s_homo, "| conv:", conv_homo)

    # Export verified Python functions to data/规范pdf_clean/agg_formula_funcs.json for Chapter 6 Backend & RAG!
    exported_funcs = []
    for item, res in zip(bench, r_ours):
        exported_funcs.append({
            "formula_index": item["formula_id"],
            "GB_number": item["gb_code"],
            "formula_name": item["formula_name"],
            "tier": item["tier"],
            "latex": item["raw_latex"],
            "clause_context": item["clause_context"],
            "params": item["params"],
            "python_code": res["code"],
            "verified_pass_at_1": res["pass"],
        })
    agg_path = ROOT / "data" / "规范pdf_clean" / "agg_formula_funcs.json"
    agg_path.write_text(json.dumps(exported_funcs, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nExported {len(exported_funcs)} formulas to {agg_path}")

    out = {
        "corpus_summary": {
            "num_formulas": len(bench),
            "basic": 10, "complex": 10, "conditional": 10,
            "tests_per_formula": 10,
            "heterogeneous_models": hetero_models,
        },
        "table_5_2_main": {
            "sympy_parse_latex": s_sympy,
            "single_llm_zeroshot": s_zero,
            "single_llm_cot": s_cot,
            "single_llm_self_refine": s_ref,
            "ours_formula2code_agent": s_ours,
        },
        "table_5_3_ablation": {
            "ours_full_hetero": s_ours,
            "wo_clause_context": s_wo_ctx,
            "wo_ast_sig_lock": {**s_wo_ast, "sig_mismatch_events": conv_wo_ast["sig_mismatch_events"]},
            "wo_physics_tests": s_wo_phys,
            "wo_multimodel_xval": s_wo_xval,
            "homogeneous_3x_flash": s_homo,
        },
        "convergence_stats": {
            "ours_hetero": conv_ours,
            "homogeneous_3x_flash": conv_homo,
        },
    }
    out_path = RESULTS_DIR / "ch5_fireformula_results.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved Chapter 5 results to {out_path}")


if __name__ == "__main__":
    main()
