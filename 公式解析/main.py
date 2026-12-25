import asyncio
import json
import math
import random
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict

from dotenv import load_dotenv
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from parse_py_func import parse_py_code
from prompt import (
    first_model_generate_code_prompt_template,
    generate_test_cases_prompt_template,
    other_model_generate_code_prompt_template,
)
from tenacity import retry, stop_after_attempt, wait_fixed

try:
    from config import llm_list
except ImportError:
    llm_list = []

load_dotenv()

DEFAULT_REL_TOL = 1e-5
DEFAULT_ABS_TOL = 1e-6
DEFAULT_MAX_RETRIES = 3

ALLOWED_SANDBOX_MODULES = {"math", "cmath", "decimal", "fractions"}


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    root_mod = (name or "").split(".")[0]
    if root_mod not in ALLOWED_SANDBOX_MODULES:
        raise ImportError(f"受限沙箱禁止导入模块: {name}")
    return __import__(name, globals, locals, fromlist, level)


SAFE_BUILTINS = {
    "abs": abs,
    "min": min,
    "max": max,
    "round": round,
    "sum": sum,
    "len": len,
    "float": float,
    "int": int,
    "bool": bool,
    "str": str,
    "list": list,
    "tuple": tuple,
    "dict": dict,
    "range": range,
    "enumerate": enumerate,
    "zip": zip,
    "pow": pow,
    "ValueError": ValueError,
    "ZeroDivisionError": ZeroDivisionError,
    "TypeError": TypeError,
    "__import__": _safe_import,
}


class State(TypedDict):
    llm_list: list[dict]
    latex_section: str
    parsed_results: list[dict]
    py_func_params_results: list[dict]
    is_retrying: bool
    need_retry_indices: list[int]
    retry_count: NotRequired[int]
    max_retries: NotRequired[int]
    use_llm_test_cases: NotRequired[bool]
    num_test_case_per_func: int
    seeds: NotRequired[list[int]]
    test_cases: list[dict]
    test_results: list[list[dict]]
    final_python_func: str
    final_py_func_params: dict
    verification_status: NotRequired[str]
    needs_human_review: NotRequired[bool]


class InputSchema(TypedDict):
    latex_section: str
    llm_list: list[dict]
    num_test_case_per_func: int
    max_retries: NotRequired[int]
    use_llm_test_cases: NotRequired[bool]


class OutputSchema(TypedDict):
    final_python_func: str
    final_py_func_params: dict
    verification_status: NotRequired[str]
    needs_human_review: NotRequired[bool]


def outputs_close(a: Any, b: Any, rel_tol: float = DEFAULT_REL_TOL, abs_tol: float = DEFAULT_ABS_TOL) -> bool:
    """Compare two function execution outputs with floating-point tolerance."""
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isnan(a) or math.isnan(b):
            return False
        return math.isclose(float(a), float(b), rel_tol=rel_tol, abs_tol=abs_tol)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b):
        return all(outputs_close(x, y, rel_tol=rel_tol, abs_tol=abs_tol) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
        return all(outputs_close(a[k], b[k], rel_tol=rel_tol, abs_tol=abs_tol) for k in a)
    return a == b


def execute_python_func_safely(func_code: str, func_name: str, inputs: dict) -> dict:
    """Execute generated Python function inside an isolated namespace with exception capture."""
    namespace: dict[str, Any] = {"__builtins__": SAFE_BUILTINS, "math": math}
    try:
        exec(func_code, namespace)
        if func_name not in namespace or not callable(namespace[func_name]):
            return {"ok": False, "output": None, "error": f"Function '{func_name}' not found or not callable"}
        result = namespace[func_name](**inputs)
        return {"ok": True, "output": result, "error": None}
    except Exception as exc:
        return {"ok": False, "output": None, "error": f"{type(exc).__name__}: {exc}"}


def majority_vote_select(
    test_results: list[list[dict]],
    num_models: int,
    rel_tol: float = DEFAULT_REL_TOL,
    abs_tol: float = DEFAULT_ABS_TOL,
) -> tuple[int | None, str]:
    """
    Determine whether all models unanimously agree across all test cases,
    or fall back to majority voting (>= ceil((K+1)/2) models mutually consistent across all cases).
    Returns: (selected_model_index_or_None, status)
    status in {"unanimous", "majority_vote", "needs_human_review"}
    """
    if not test_results or num_models == 0:
        return None, "needs_human_review"

    def models_agree_all_cases(idx_a: int, idx_b: int) -> bool:
        for case_res in test_results:
            ra, rb = case_res[idx_a], case_res[idx_b]
            if not ra.get("ok", True) or not rb.get("ok", True):
                return False
            if not outputs_close(ra["output"], rb["output"], rel_tol=rel_tol, abs_tol=abs_tol):
                return False
        return True

    # 1. Check unanimous agreement across all valid models
    all_ok = all(r.get("ok", True) for case_res in test_results for r in case_res)
    if all_ok and all(models_agree_all_cases(0, m) for m in range(1, num_models)):
        return 0, "unanimous"

    # 2. Cluster models by mutual agreement across all test cases
    clusters: list[list[int]] = []
    for m in range(num_models):
        if not all(case_res[m].get("ok", True) for case_res in test_results):
            continue
        placed = False
        for cluster in clusters:
            if models_agree_all_cases(cluster[0], m):
                cluster.append(m)
                placed = True
                break
        if not placed:
            clusters.append([m])

    threshold = math.ceil((num_models + 1) / 2)
    best_cluster = max(clusters, key=len) if clusters else []
    if len(best_cluster) >= threshold:
        return best_cluster[0], "majority_vote"
    return None, "needs_human_review"


@retry(stop=stop_after_attempt(3), wait=wait_fixed(1))
async def parse_section_to_python_task_with_delay(
    llm, prompt_template, invoke_kwargs: dict, index: int, delay: float = 0.0
):
    if delay > 0:
        await asyncio.sleep(index * delay)
    json_parser = JsonOutputParser()
    chain = prompt_template | llm | json_parser
    response = await chain.ainvoke({**invoke_kwargs})
    return response


async def parse_section_to_python(input: InputSchema) -> dict:
    llm = ChatOpenAI(
        model=input["llm_list"][0]["MODEL_NAME"],
        api_key=input["llm_list"][0]["API_KEY"],
        base_url=input["llm_list"][0]["API_BASE_URL"],
    )
    parsed_result = await parse_section_to_python_task_with_delay(
        llm,
        first_model_generate_code_prompt_template,
        {"section_content": input["latex_section"]},
        0,
        delay=0.0,
    )
    return {
        "parsed_results": [
            {**parsed_result, "model_name": input["llm_list"][0]["MODEL_NAME"]}
        ],
        "retry_count": 0,
        "max_retries": input.get("max_retries", DEFAULT_MAX_RETRIES),
        "use_llm_test_cases": input.get("use_llm_test_cases", False),
    }


def extract_params_from_py_func(state: State) -> dict:
    first_model_parsed_result = state["parsed_results"][0]
    if "python_func" not in first_model_parsed_result:
        raise ValueError("第一个模型的解析结果中没有python_func字段，无法提取参数信息")
    first_model_py_func_params_result = parse_py_code(
        first_model_parsed_result["python_func"]
    )
    return {"py_func_params_results": [first_model_py_func_params_result]}


async def parse_section_to_python_for_all_models(state: State) -> dict:
    """根据第一个模型生成的签名契约与条款文本并行生成其余异构模型的 Python 函数。"""
    is_retrying = state.get("is_retrying", False)
    need_generate_indices = (
        state["need_retry_indices"]
        if is_retrying
        else list(range(1, len(state["llm_list"])))
    )
    first_model_py_func_params_result = state["py_func_params_results"][0]
    function_info = json.dumps(
        first_model_py_func_params_result["signature"], ensure_ascii=False
    )

    tasks = []
    for index, model_idx in enumerate(need_generate_indices):
        llm_config = state["llm_list"][model_idx]
        llm = ChatOpenAI(
            model=llm_config["MODEL_NAME"],
            api_key=llm_config["API_KEY"],
            base_url=llm_config["API_BASE_URL"],
        )
        # 重试时全部模型（含主模型 0）均严格遵循已有签名契约，避免引发下轮签名失配
        prompt_tpl = other_model_generate_code_prompt_template
        invoke_kwargs = {
            "section_content": state["latex_section"],
            "function_info": function_info,
        }
        tasks.append(
            parse_section_to_python_task_with_delay(
                llm, prompt_tpl, invoke_kwargs, index, delay=0.0
            )
        )

    parsed_results = await asyncio.gather(*tasks)
    new_parsed_results = list(state["parsed_results"])
    for i, item in enumerate(parsed_results):
        model_idx = need_generate_indices[i]
        entry = {**item, "model_name": state["llm_list"][model_idx]["MODEL_NAME"]}
        if model_idx == len(new_parsed_results):
            new_parsed_results.append(entry)
        elif model_idx > len(new_parsed_results):
            raise ValueError(
                f"生成的模型索引 {model_idx} 超过当前解析结果列表长度 {len(new_parsed_results)}"
            )
        else:
            new_parsed_results[model_idx] = entry

    return {"parsed_results": new_parsed_results}


def extract_params_from_py_func_for_all_models(state: State) -> dict:
    parsed_results = state["parsed_results"]
    is_retrying = state.get("is_retrying", False)
    need_generate_indices = (
        state["need_retry_indices"]
        if is_retrying
        else list(range(1, len(state["llm_list"])))
    )
    py_func_params_results = list(state["py_func_params_results"])
    for model_idx in need_generate_indices:
        single_model_parsed = parsed_results[model_idx]
        py_func_params_result = parse_py_code(single_model_parsed["python_func"])
        if model_idx == len(py_func_params_results):
            py_func_params_results.append(py_func_params_result)
        elif model_idx > len(py_func_params_results):
            raise ValueError(
                f"模型索引 {model_idx} 超过当前函数参数结果列表长度 {len(py_func_params_results)}"
            )
        else:
            py_func_params_results[model_idx] = py_func_params_result
    return {"py_func_params_results": py_func_params_results}


def assert_same_function_signature(
    state: State,
) -> Command[Literal["parse_section_to_python_for_all_models", "generate_test_cases", END]]:
    """通过 AST 签名比对检验所有异构模型的函数名、参数名、参数类型与返回值类型是否一致。"""
    first_signature = state["py_func_params_results"][0]["signature"]
    need_retry_indices = []
    for i, py_func_params_result in enumerate(
        state["py_func_params_results"][1:], start=1
    ):
        if py_func_params_result["signature"] != first_signature:
            need_retry_indices.append(i)

    retry_count = state.get("retry_count", 0)
    max_retries = state.get("max_retries", DEFAULT_MAX_RETRIES)

    if need_retry_indices:
        if retry_count >= max_retries:
            return Command(
                update={
                    "is_retrying": False,
                    "need_retry_indices": [],
                    "final_python_func": state["parsed_results"][0]["python_func"],
                    "final_py_func_params": state["py_func_params_results"][0],
                    "verification_status": "signature_mismatch_max_retries",
                    "needs_human_review": True,
                },
                goto=END,
            )
        return Command(
            update={
                "is_retrying": True,
                "need_retry_indices": need_retry_indices,
                "retry_count": retry_count + 1,
            },
            goto="parse_section_to_python_for_all_models",
        )

    return Command(
        update={"is_retrying": False, "need_retry_indices": []},
        goto="generate_test_cases",
    )


def _generate_random_domain_safe_cases(signature: dict, num_cases: int, seed: int | None = None) -> list[dict]:
    rng = random.Random(seed)
    test_cases = []
    for _ in range(num_cases):
        test_case = {}
        for param in signature["params"]:
            param_name = param["name"]
            param_type = (param["type"] or "float").strip()
            if "float" in param_type:
                test_case[param_name] = round(rng.uniform(0.1, 100.0), 4)
            elif "int" in param_type:
                test_case[param_name] = rng.randint(1, 100)
            elif "bool" in param_type:
                test_case[param_name] = rng.choice([True, False])
            else:
                test_case[param_name] = round(rng.uniform(0.1, 100.0), 4)
        test_cases.append(test_case)
    return test_cases


async def generate_test_cases(state: State) -> dict:
    """结合 AST 签名与物理含义生成测试用例；支持 LLM 物理值域采样并回退至域安全随机采样。"""
    first_meta = state["py_func_params_results"][0]
    signature, docstring = first_meta["signature"], first_meta["docstring"]
    num_cases = state["num_test_case_per_func"]

    if state.get("use_llm_test_cases", False) and state.get("llm_list"):
        try:
            cfg = state["llm_list"][0]
            llm = ChatOpenAI(
                model=cfg["MODEL_NAME"],
                api_key=cfg["API_KEY"],
                base_url=cfg["API_BASE_URL"],
            )
            chain = generate_test_cases_prompt_template | llm | JsonOutputParser()
            res = await chain.ainvoke(
                {
                    "num_test_cases": num_cases,
                    "section_content": state["latex_section"],
                    "signature": json.dumps(signature, ensure_ascii=False),
                    "docstring": json.dumps(docstring, ensure_ascii=False),
                }
            )
            cases = res.get("test_cases", [])
            if isinstance(cases, list) and len(cases) > 0:
                return {"test_cases": cases}
        except Exception as exc:
            print(f"LLM 物理值域用例生成回退至域安全随机采样: {exc}")

    seeds = state.get("seeds")
    seed = seeds[0] if seeds else None
    return {"test_cases": _generate_random_domain_safe_cases(signature, num_cases, seed=seed)}


def execute_test_cases(state: State) -> dict:
    """在隔离沙箱命名空间中执行所有异构模型函数并捕获输出及异常。"""
    py_func_params_results = state["py_func_params_results"]
    test_cases = state["test_cases"]
    parsed_results = state["parsed_results"]
    test_results = []

    for case in test_cases:
        single_case_results = []
        for parsed_result, py_func_params_result in zip(
            parsed_results, py_func_params_results
        ):
            func_name = py_func_params_result["signature"]["func_name"]
            func_code = parsed_result["python_func"]
            exec_info = execute_python_func_safely(func_code, func_name, case)
            single_case_results.append(
                {
                    "model_name": parsed_result["model_name"],
                    "func_name": func_name,
                    "input": case,
                    "ok": exec_info["ok"],
                    "output": exec_info["output"],
                    "error": exec_info["error"],
                }
            )
        test_results.append(single_case_results)
    return {"test_results": test_results}


def verify_test_results(
    state: State,
) -> Command[Literal["parse_section_to_python_for_all_models", END]]:
    """基于相对/绝对浮点容差进行多模型交叉一致性验证；超限触发多数投票熔断仲裁。"""
    test_results = state["test_results"]
    num_models = len(state["parsed_results"])
    retry_count = state.get("retry_count", 0)
    max_retries = state.get("max_retries", DEFAULT_MAX_RETRIES)

    selected_idx, status = majority_vote_select(test_results, num_models)

    if status == "unanimous" and selected_idx is not None:
        return Command(
            update={
                "is_retrying": False,
                "need_retry_indices": [],
                "final_python_func": state["parsed_results"][selected_idx]["python_func"],
                "final_py_func_params": state["py_func_params_results"][selected_idx],
                "verification_status": "unanimous",
                "needs_human_review": False,
            },
            goto=END,
        )

    if retry_count < max_retries:
        # 修复原版 append(range(...)) 列表嵌套 Bug：展开为正确的模型索引整数列表
        need_retry_indices = list(range(num_models))
        return Command(
            update={
                "is_retrying": True,
                "need_retry_indices": need_retry_indices,
                "retry_count": retry_count + 1,
            },
            goto="parse_section_to_python_for_all_models",
        )

    # 达到最大重试轮次上限：执行多数投票熔断仲裁或转入人工复核队列
    if status == "majority_vote" and selected_idx is not None:
        return Command(
            update={
                "is_retrying": False,
                "need_retry_indices": [],
                "final_python_func": state["parsed_results"][selected_idx]["python_func"],
                "final_py_func_params": state["py_func_params_results"][selected_idx],
                "verification_status": "majority_vote",
                "needs_human_review": True,
            },
            goto=END,
        )

    return Command(
        update={
            "is_retrying": False,
            "need_retry_indices": [],
            "final_python_func": state["parsed_results"][0]["python_func"],
            "final_py_func_params": state["py_func_params_results"][0],
            "verification_status": "needs_human_review",
            "needs_human_review": True,
        },
        goto=END,
    )


graph = StateGraph(
    state_schema=State, input_schema=InputSchema, output_schema=OutputSchema
)
graph.add_node("parse_section_to_python", parse_section_to_python)
graph.add_node("extract_params_from_py_func", extract_params_from_py_func)
graph.add_node("parse_section_to_python_for_all_models", parse_section_to_python_for_all_models)
graph.add_node("extract_params_from_py_func_for_all_models", extract_params_from_py_func_for_all_models)
graph.add_node("assert_same_function_signature", assert_same_function_signature)
graph.add_node("generate_test_cases", generate_test_cases)
graph.add_node("execute_test_cases", execute_test_cases)
graph.add_node("verify_test_results", verify_test_results)

graph.add_edge(START, "parse_section_to_python")
graph.add_edge("parse_section_to_python", "extract_params_from_py_func")
graph.add_edge("extract_params_from_py_func", "parse_section_to_python_for_all_models")
graph.add_edge("parse_section_to_python_for_all_models", "extract_params_from_py_func_for_all_models")
graph.add_edge("extract_params_from_py_func_for_all_models", "assert_same_function_signature")
graph.add_edge("generate_test_cases", "execute_test_cases")
graph.add_edge("execute_test_cases", "verify_test_results")

agent = graph.compile(checkpointer=InMemorySaver())


async def main():
    config: RunnableConfig = {"configurable": {"thread_id": "test"}}
    latex_section = (
        "1 根据住宅配置的卫生器具给水当量、使用人数、用水定额、使用时数及小时变化系数，"
        "可按下式计算出最大用水时卫生器具给水当量平均出流概率：\n\n"
        "$$\nU_{\\mathrm{o}} = \\frac{100q_{\\mathrm{L}}mK_{\\mathrm{h}}}{0.2\\cdot N_{\\mathrm{G}}\\cdot T\\cdot 3600} (\\%) \\tag{3.7.5 - 1}\n$$\n\n"
        "式中：U。——生活给水管道的最大用水时卫生器具给水当量平均出流概率 (%)\n"
        "qL——最高用水日的用水定额 [L/(人·d)]\n"
        "m——每户用水人数\n"
        "Kh——小时变化系数\n"
        "NG——每户设置的卫生器具给水当量数\n"
        "T——用水时数(h)\n"
    )
    result = await agent.ainvoke(
        {
            "latex_section": latex_section,
            "llm_list": llm_list,
            "num_test_case_per_func": 5,
            "max_retries": 3,
            "use_llm_test_cases": True,
        },
        config=config,
    )
    print(result)


if __name__ == "__main__":
    asyncio.run(main())
