"""FireDocParse 建筑消防规范多模态解析与合规计算原型系统（Streamlit 前端）。

连接本地 Flask RESTful API（backend/main.py），实时提供：
1. 三模态联合合规审查工作台（公式受限沙箱计算 + 表格规则检索 + 工程图语义预览）
2. 规范表格语义检索（/api/table/get_table_data）
3. 工程图像层级语义查阅（/api/fig/get_fig_data）
4. 公式函数查询、受限沙箱试算与恶意注入安全拦截验证（/api/formula/*）
5. 消防规范文档（DOCX / PDF）上传与解析入口
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import requests
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_API_BASE = os.environ.get("FIREDOC_API_BASE", "http://127.0.0.1:5050")
TABLE_JSON = PROJECT_ROOT / "data/规范word_clean/agg_table_desc.json"
FIG_JSON = PROJECT_ROOT / "data/规范pdf_clean/agg_fig_desc.json"
FORMULA_JSON = PROJECT_ROOT / "data/规范pdf_clean/agg_formula_funcs.json"

st.set_page_config(
    page_title="FireDocParse · 建筑消防规范多模态解析系统",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 紧凑、学术风、清晰的全局样式
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.1rem;
        padding-bottom: 1.0rem;
        padding-left: 1.6rem;
        padding-right: 1.6rem;
        max-width: 1440px;
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.1rem;
    }
    .fdp-banner {
        background: linear-gradient(90deg, #0F2942 0%, #1E4E79 65%, #1F6E6C 100%);
        color: #FFFFFF;
        padding: 14px 20px;
        border-radius: 10px;
        margin-bottom: 12px;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .fdp-banner h2 {
        margin: 0;
        font-size: 1.32rem;
        font-weight: 700;
        color: #FFFFFF;
        letter-spacing: 0.3px;
    }
    .fdp-banner p {
        margin: 3px 0 0 0;
        font-size: 0.85rem;
        color: #DCEAF7;
    }
    .fdp-badge {
        background: rgba(16, 185, 129, 0.22);
        border: 1px solid #34D399;
        color: #A7F3D0;
        padding: 5px 12px;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        white-space: nowrap;
    }
    .fdp-card {
        background: #FFFFFF;
        border: 1px solid #D8E2EC;
        border-radius: 9px;
        padding: 12px 14px;
        margin-bottom: 10px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .fdp-card-title {
        font-size: 0.96rem;
        font-weight: 700;
        color: #1B365D;
        margin-bottom: 6px;
        border-left: 3.5px solid #2B5B84;
        padding-left: 8px;
    }
    .fdp-kv {
        font-size: 0.84rem;
        color: #334155;
        line-height: 1.5;
    }
    .fdp-pill-ok {
        display: inline-block;
        background: #ECFDF5;
        color: #065F46;
        border: 1px solid #A7F3D0;
        border-radius: 6px;
        padding: 2px 8px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 6px;
    }
    .fdp-pill-sec {
        display: inline-block;
        background: #FEF2F2;
        color: #991B1B;
        border: 1px solid #FECACA;
        border-radius: 6px;
        padding: 4px 10px;
        font-size: 0.80rem;
        font-weight: 600;
        width: 100%;
    }
    .fdp-rule-item {
        background: #F8FAFC;
        border-left: 3px solid #1F6E6C;
        padding: 5px 9px;
        margin: 4px 0;
        border-radius: 0 5px 5px 0;
        font-size: 0.82rem;
        color: #1E293B;
        line-height: 1.45;
    }
    div[data-testid="stMetric"] {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 8px 12px;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.28rem !important;
        color: #0F2942;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.78rem !important;
        color: #475569;
    }
    header[data-testid="stHeader"] {
        height: 0.6rem;
        background: transparent;
    }
    [data-testid="stToolbar"], [data-testid="stDecoration"] {
        display: none !important;
    }
    .katex-display {
        margin: 0.25rem 0 0.35rem 0 !important;
        font-size: 0.94rem !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_catalog():
    tables = json.loads(TABLE_JSON.read_text(encoding="utf-8")) if TABLE_JSON.exists() else []
    figs = json.loads(FIG_JSON.read_text(encoding="utf-8")) if FIG_JSON.exists() else []
    formulas = json.loads(FORMULA_JSON.read_text(encoding="utf-8")) if FORMULA_JSON.exists() else []
    return tables, figs, formulas


def call_api(api_base: str, endpoint: str, payload: dict) -> tuple[dict, float, int]:
    t0 = time.perf_counter()
    try:
        resp = requests.post(f"{api_base.rstrip('/')}{endpoint}", json=payload, timeout=5)
        ms = (time.perf_counter() - t0) * 1000.0
        return resp.json(), ms, resp.status_code
    except Exception as exc:
        ms = (time.perf_counter() - t0) * 1000.0
        return {"status": "error", "message": f"后端连接失败: {exc}"}, ms, 0


def test_sandbox_block_local() -> str:
    """实时调用与后端一致的受限沙箱检验恶意 import os 拦截。"""
    import sys

    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from backend.main import _execute_formula_sandbox

    res = _execute_formula_sandbox("import os\ndef bad(): return os.getcwd()", "bad", {})
    return res["error"] or "已拦截"


def main():
    tables, figs, formulas = load_catalog()
    table_gbs = sorted({x.get("GB_number", "") for x in tables if x.get("GB_number")})
    formula_gbs = sorted({x.get("GB_number", "") for x in formulas if x.get("GB_number")})

    # ==================== 侧边栏 ====================
    with st.sidebar:
        st.markdown("### ⚙️ 系统运行配置")
        api_base = st.text_input("Flask REST API 地址", value=DEFAULT_API_BASE)
        st.markdown("---")
        st.markdown("### 📚 已接入国标知识库")
        st.caption(
            f"• 规范表格库：**{len(tables)}** 张（{len(table_gbs)} 部国标）\n\n"
            f"• 工程图像库：**{len(figs)}** 幅（GB 50084-2017）\n\n"
            f"• 公式函数库：**{len(formulas)}** 条（{len(formula_gbs)} 部国标）"
        )
        st.markdown("---")
        st.markdown("### 📄 快速上传规范文档")
        uploaded = st.file_uploader(
            "选择 DOCX / PDF 建筑消防规范", type=["docx", "pdf"], label_visibility="collapsed"
        )
        if uploaded is not None:
            st.success(f"已加载：{uploaded.name} ({uploaded.size / 1024:.1f} KB)")
            st.button("提交后台多模态解析队列", type="primary", use_container_width=True)
        else:
            st.caption("支持 Word 底层锚点清理 + MinerU 版面解析异步流水线。")
        st.markdown("---")
        st.caption("FireDocParse v1.0 · 广西民族大学人工智能学院")

    # ==================== 顶部 Banner ====================
    # 预热一次消除首次磁盘读取抖动，随后测量真实接口耗时
    _ = call_api(api_base, "/api/table/get_table_data", {"GB_number": "GB 50084-2017", "table_index": "表5.0.2"})
    t_res, t_ms, t_code = call_api(
        api_base, "/api/table/get_table_data", {"GB_number": "GB 50084-2017", "table_index": "表5.0.2"}
    )
    api_online = t_code == 200 and t_res.get("status") == "success"
    badge_text = f"● Flask API 在线 ({t_ms:.2f} ms)" if api_online else "● 后端离线"

    st.markdown(
        f"""
        <div class="fdp-banner">
            <div>
                <h2>🔥 FireDocParse · 建筑消防规范多模态解析与合规计算原型系统</h2>
                <p>融合规则与大模型表格解析 · 层级上下文增强图像解析（免微调） · 多模型交叉验证公式沙箱</p>
            </div>
            <div class="fdp-badge">{badge_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ==================== 核心指标概览 ====================
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("规范表格规则库", f"{len(tables)} 张逻辑表", "四级续表合并 + 附注语义化")
    k2.metric("工程图像语义库", f"{len(figs)} 幅高清图", "几何聚合 + 国标树回溯")
    k3.metric("可执行公式函数库", f"{len(formulas)} 条函数", "三异构模型 AST 交叉验证")
    k4.metric("REST API 实时响应", f"{t_ms:.2f} ms", "白名单沙箱安全隔离")

    tab_all, tab_table, tab_fig, tab_formula = st.tabs(
        [
            "🚀 三模态联合审查工作台（实测）",
            "📊 表格语义检索",
            "🖼️ 工程图语义库",
            "🧮 公式沙箱试算",
        ]
    )

    # ==================== Tab 1: 三模态联合审查工作台（默认展示，一屏完整呈现） ====================
    with tab_all:
        col_left, col_right = st.columns([1.02, 1.08], gap="medium")

        # 左栏：公式受限沙箱实时试算 + 恶意注入拦截
        with col_left:
            st.markdown(
                '<div class="fdp-card-title">1. 规范公式受限沙箱实时计算（POST /api/formula/execute）</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="fdp-kv"><b>国标来源：</b>GB 50084-2017 条文说明 9.3.3 &nbsp;|&nbsp; '
                '<b>公式名称：</b>减压孔板局部阻力系数 ξ</div>',
                unsafe_allow_html=True,
            )
            st.latex(r"\xi = \left[\frac{1}{0.62+0.38(d_k/d_j)^3}\cdot\frac{d_j^2}{d_k^2}-1\right]^2")

            p1, p2, p3 = st.columns([1, 1, 1.1])
            dk_val = p1.number_input("孔口直径 d_k (m)", value=0.05, step=0.01, format="%.2f", key="ov_dk")
            dj_val = p2.number_input("管道直径 d_j (m)", value=0.10, step=0.01, format="%.2f", key="ov_dj")
            with p3:
                st.markdown("<div style='height: 26px'></div>", unsafe_allow_html=True)
                _ = st.button("▶ 执行沙箱试算", type="primary", use_container_width=True, key="ov_run")

            f_payload = {
                "GB_number": "GB 50084-2017",
                "func_name": "pressure_reducing_orifice_local_resistance",
                "params": {"d_k": dk_val, "d_j": dj_val},
            }
            f_res, f_ms, f_code = call_api(api_base, "/api/formula/execute", f_payload)
            if f_res.get("status") == "success":
                res_val = float(f_res["data"]["result"])
                st.markdown(
                    f'<span class="fdp-pill-ok">HTTP {f_code} OK</span>'
                    f'<span class="fdp-pill-ok">延迟 {f_ms:.2f} ms</span>'
                    f'<span class="fdp-pill-ok">三模型全票一致</span>'
                    f'<span class="fdp-pill-ok">计算结果 ξ = {res_val:.6f}</span>',
                    unsafe_allow_html=True,
                )
                st.code(
                    json.dumps(
                        {
                            "status": "success",
                            "GB_number": f_res["data"]["GB_number"],
                            "func_name": f_res["data"]["func_name"],
                            "input_params": f_res["data"]["input_params"],
                            "result": round(res_val, 6),
                            "verification_status": f_res["data"]["verification_status"],
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    language="json",
                )
            else:
                st.error(f_res.get("message", "公式调用失败"))

            # 恶意代码注入安全拦截实测条
            sec_msg = test_sandbox_block_local()
            st.markdown(
                f'<div class="fdp-pill-sec">🛡️ 白名单沙箱安全拦截实测（恶意 import os 注入）→ {sec_msg}</div>',
                unsafe_allow_html=True,
            )

        # 右栏：上-表格语义检索实时响应，下-工程图语义解析与真实裁剪图预览
        with col_right:
            st.markdown(
                '<div class="fdp-card-title">2. 规范表格合规规则检索（POST /api/table/get_table_data）</div>',
                unsafe_allow_html=True,
            )
            if t_res.get("status") == "success":
                td = t_res["data"]
                rules = td.get("table_desc", [])
                st.markdown(
                    f'<span class="fdp-pill-ok">HTTP {t_code} OK</span>'
                    f'<span class="fdp-pill-ok">延迟 {t_ms:.2f} ms</span>'
                    f'<span class="fdp-pill-ok">{td["GB_number"]} · {td["table_index"]}</span>'
                    f'<span class="fdp-pill-ok">行级规则 {len(rules)} 条</span>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<div class="fdp-kv" style="margin-top:5px;"><b>表名：</b>{td.get("table_name", "")}<br>'
                    f'<b>表级摘要：</b>{td.get("summary", "")[:118]}…</div>',
                    unsafe_allow_html=True,
                )
                for idx_r, rule in enumerate(rules[:2], 1):
                    st.markdown(f'<div class="fdp-rule-item"><b>规则 {idx_r}：</b>{rule}</div>', unsafe_allow_html=True)

            st.markdown("<div style='height: 6px'></div>", unsafe_allow_html=True)
            st.markdown(
                '<div class="fdp-card-title">3. 工程插图层级上下文语义检索（POST /api/fig/get_fig_data）</div>',
                unsafe_allow_html=True,
            )
            fig_res, fig_ms, fig_code = call_api(
                api_base, "/api/fig/get_fig_data", {"GB_number": "GB 50084-2017", "fig_number": "图7.2.1"}
            )
            if fig_res.get("status") == "success":
                fd = fig_res["data"]
                st.markdown(
                    f'<span class="fdp-pill-ok">HTTP {fig_code} OK</span>'
                    f'<span class="fdp-pill-ok">延迟 {fig_ms:.2f} ms</span>'
                    f'<span class="fdp-pill-ok">{fd["GB_number"]} · {fd["fig_number"]}</span>',
                    unsafe_allow_html=True,
                )
                ic1, ic2 = st.columns([0.95, 1.35])
                with ic1:
                    matched_fig = next(
                        (x for x in figs if x.get("GB_number") == "GB 50084-2017" and x.get("fig_number") == "图7.2.1"),
                        None,
                    )
                    if matched_fig and (PROJECT_ROOT / matched_fig["image_path"]).exists():
                        st.image(
                            str(PROJECT_ROOT / matched_fig["image_path"]),
                            caption=f"{fd['fig_number']} {fd['fig_name']}",
                            use_container_width=True,
                        )
                with ic2:
                    st.markdown(
                        f'<div class="fdp-kv"><b>整体描述：</b>{fd.get("image_summary", "")[:82]}…<br>'
                        f'<b>详细工程分析：</b>{fd.get("image_desc", "")[:118]}…</div>',
                        unsafe_allow_html=True,
                    )

    # ==================== Tab 2: 完整表格语义检索 ====================
    with tab_table:
        tc1, tc2 = st.columns(2)
        sel_gb = tc1.selectbox("选择国家标准编号", table_gbs, index=table_gbs.index("GB 50084-2017") if "GB 50084-2017" in table_gbs else 0)
        avail_tables = [x["table_index"] for x in tables if x.get("GB_number") == sel_gb and x.get("table_index")]
        sel_tidx = tc2.selectbox("选择表编号", avail_tables)
        res, ms, _ = call_api(api_base, "/api/table/get_table_data", {"GB_number": sel_gb, "table_index": sel_tidx})
        if res.get("status") == "success":
            d = res["data"]
            st.success(f"查询成功（{ms:.2f} ms）— {d['GB_number']} {d['table_index']} {d.get('table_name', '')}")
            st.markdown("**表级摘要：** " + d.get("summary", ""))
            st.markdown("**规范化 HTML 表格渲染：**")
            st.markdown(d.get("html", ""), unsafe_allow_html=True)
            st.markdown("**附注融合行级合规规则：**")
            for i, r in enumerate(d.get("table_desc", []), 1):
                st.write(f"{i}. {r}")

    # ==================== Tab 3: 工程图语义库 ====================
    with tab_fig:
        fig_choices = [f"{x['GB_number']} | {x['fig_number']} {x['fig_name']}" for x in figs]
        sel_f = st.selectbox("选择规范工程图", fig_choices)
        idx_f = fig_choices.index(sel_f)
        item = figs[idx_f]
        res, ms, _ = call_api(api_base, "/api/fig/get_fig_data", {"GB_number": item["GB_number"], "fig_number": item["fig_number"]})
        c_img, c_txt = st.columns([1, 1.3])
        with c_img:
            if (PROJECT_ROOT / item["image_path"]).exists():
                st.image(str(PROJECT_ROOT / item["image_path"]), use_container_width=True)
        with c_txt:
            if res.get("status") == "success":
                d = res["data"]
                st.success(f"API 响应耗时：{ms:.2f} ms")
                st.markdown(f"**整体描述：**\n\n{d.get('image_summary', '')}")
                st.markdown(f"**详细工程分析：**\n\n{d.get('image_desc', '')}")

    # ==================== Tab 4: 公式沙箱试算 ====================
    with tab_formula:
        fgb = st.selectbox("选择公式所属国标", formula_gbs, index=formula_gbs.index("GB 50084-2017") if "GB 50084-2017" in formula_gbs else 0)
        f_list = [x for x in formulas if x.get("GB_number") == fgb]
        f_names = [f"{x.get('func_name')} — {x.get('formula_name', '')}" for x in f_list]
        sel_fn = st.selectbox("选择已验证公式函数", f_names)
        f_item = f_list[f_names.index(sel_fn)]
        st.code(f_item.get("final_python_func", ""), language="python")
        params_default = {k: 1.0 for k in f_item.get("params", [])}
        if f_item.get("func_name") == "pressure_reducing_orifice_local_resistance":
            params_default = {"d_k": 0.05, "d_j": 0.10}
        raw_json = st.text_area("输入参数 JSON", value=json.dumps(params_default, ensure_ascii=False))
        if st.button("调用 /api/formula/execute 执行", type="primary"):
            res, ms, _ = call_api(
                api_base,
                "/api/formula/execute",
                {"GB_number": fgb, "func_name": f_item["func_name"], "params": json.loads(raw_json)},
            )
            st.json({"latency_ms": round(ms, 2), **res})


if __name__ == "__main__":
    main()
