import asyncio
import json
import random
from pathlib import Path
from typing import Literal, TypedDict

from config import llm_list
from dotenv import load_dotenv
from extract_sections_with_math import extract_sections_with_math
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from parse_py_func import parse_py_code
from prompt import (
    first_model_generate_code_prompt_template,
    other_model_generate_code_prompt_template,
)
from temp import origin_state
from tenacity import retry, stop_after_attempt, wait_fixed

load_dotenv()


class State(TypedDict):
    llm_list: list[
        dict
    ]  # llm配置列表，每个llm配置包含API_BASE_URL、API_KEY、MODEL_NAME等信息,使用多个模型来生成python代码
    latex_section: str  # 需要解析的markdown中的latex部分内容
    parsed_results: list[dict]
    # 解析之后生成的python代码，[{"python_func":str},...]
    py_func_params_results: list[dict]
    # 从python代码中解析出的函数参数信息，[{"signature":dict,"docstring":dict},...]
    is_retrying: bool  # 是否正在重试
    need_retry_indices: list[int]  # 需要重试的模型的索引列表

    num_test_case_per_func: int  # 每个函数生成的测试用例数量
    seeds: list[int]  # 随机数种子，控制测试用例生成的随机性

    test_cases: list[
        dict
    ]  # 生成的测试用例列表，[{"param1":value1,"param2":value2,...},...]
    test_results: list[
        dict
    ]  # 执行测试用例的结果， [{"func_name":str,"input":dict,"output":value},...]，记录函数名称、输入参数和输出结果
    final_python_func: str  # 最终输出给user的python代码
    final_py_func_params: dict  # 最终输出给用户的python代码的函数签名和docstring


class InputSchema(TypedDict):
    latex_section: str
    llm_list: list[
        dict
    ]  # llm配置列表，每个llm配置包含API_BASE_URL、API_KEY、MODEL_NAME等信息,使用多个模型来生成python代码
    num_test_case_per_func: int  # 每个函数生成的测试用例数量


class OutputSchema(TypedDict):
    final_python_func: str  # 生成的python函数代码
    final_py_func_params: dict  # 从python函数代码中解析出的函数参数信息，包括函数名称、参数名称、参数类型、返回值类型等


# node
# def extract_sections(
#     input: InputSchema,
# ) -> State:
#     with open(input["markdown_path"], "r", encoding="utf-8") as f:
#         md_text = f.read()
#     results = extract_sections_with_math(md_text)
#     with open("extracted_sections.json", "w", encoding="utf-8") as f:
#         json.dump(results["sections"], f, ensure_ascii=False, indent=4)
#     return {"section_results": results["sections"], "llm_list": input["llm_list"]}


# task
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


# node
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
        ]
    }


# node
def extract_params_from_py_func(state: State) -> dict:
    first_model_parsed_result = state["parsed_results"][0]
    if "python_func" not in first_model_parsed_result:
        raise ValueError("第一个模型的解析结果中没有python_func字段，无法提取参数信息")
    else:
        first_model_py_func_params_result = parse_py_code(
            first_model_parsed_result["python_func"]
        )
    return {"py_func_params_results": [first_model_py_func_params_result]}


# node
async def parse_section_to_python_for_all_models(state: State) -> dict:
    """根据第一个模型的生成的结果的参数信息以及markdown的结果来生成所有模型的python函数代码"""
    is_retrying = state.get("is_retrying", False)
    need_generate_indices = (
        state["need_retry_indices"]
        if is_retrying
        else list(range(1, len(state["llm_list"])))
    )

    first_model_py_func_params_result = state["py_func_params_results"][
        0
    ]  # 第一个模型的解析结果

    function_info = json.dumps(
        first_model_py_func_params_result["signature"], ensure_ascii=False
    )  # 将函数的签名信息转换为json字符串
    tasks = []
    for index, need_generate_indice in enumerate(need_generate_indices):
        llm_config = state["llm_list"][need_generate_indice]
        llm = ChatOpenAI(
            model=llm_config["MODEL_NAME"],
            api_key=llm_config["API_KEY"],
            base_url=llm_config["API_BASE_URL"],
        )
        tasks.append(
            parse_section_to_python_task_with_delay(
                llm,
                other_model_generate_code_prompt_template,
                {
                    "section_content": state["latex_section"],
                    "function_info": function_info,
                },
                index,
                delay=0.0,
            )
        )

    parsed_results = await asyncio.gather(*tasks)
    new_parsed_results = state["parsed_results"]
    for i, item in enumerate(parsed_results):
        if need_generate_indices[i] == len(new_parsed_results):
            new_parsed_results.append(
                {
                    **item,
                    "model_name": state["llm_list"][need_generate_indices[i]][
                        "MODEL_NAME"
                    ],
                }
            )
        elif need_generate_indices[i] > len(new_parsed_results):
            raise ValueError(
                f"生成的模型的索引 {need_generate_indices[i]} 超过了当前解析结果列表的长度 {len(new_parsed_results)}，无法插入解析结果"
            )
        else:
            new_parsed_results[need_generate_indices[i]] = {
                **item,
                "model_name": state["llm_list"][need_generate_indices[i]]["MODEL_NAME"],
            }

    return {"parsed_results": new_parsed_results}


# node
def extract_params_from_py_func_for_all_models(state: State) -> dict:
    parsed_results = state["parsed_results"]
    is_retrying = state.get("is_retrying", False)
    need_generate_indices = (
        state["need_retry_indices"]
        if is_retrying
        else list(range(1, len(state["llm_list"])))
    )
    py_func_params_results = state["py_func_params_results"]  # 已经提取的函数参数信息
    for need_generate_indice in need_generate_indices:
        single_model_parsed_results = parsed_results[need_generate_indice]
        if "python_func" in single_model_parsed_results:
            py_func_params_result = parse_py_code(
                single_model_parsed_results["python_func"]
            )
        if need_generate_indice == len(py_func_params_results):
            py_func_params_results.append(py_func_params_result)
        elif need_generate_indice > len(py_func_params_results):
            raise ValueError(
                f"生成的模型的索引 {need_generate_indice} 超过了当前函数参数结果列表的长度 {len(py_func_params_results)}，无法插入函数参数结果"
            )
        else:
            py_func_params_results[need_generate_indice] = py_func_params_result
    return {"py_func_params_results": py_func_params_results}


# node
def assert_same_function_signature(
    state: State,
) -> Command[Literal["parse_section_to_python_for_all_models", "generate_test_cases"]]:
    """判断不同模型生成的函数的函数名称、参数名称、参数类型、返回值类型是否一致"""
    with open("state.json", "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=4)
    first_signature = state["py_func_params_results"][0]["signature"]
    need_retry_indices = []
    for i, py_func_params_result in enumerate(
        state["py_func_params_results"][1:], start=1
    ):
        signature = py_func_params_result["signature"]
        if signature != first_signature:
            need_retry_indices.append(i)
    if len(need_retry_indices) > 0:
        print(
            f"以下模型生成的函数的签名信息与第一个模型生成的函数的签名信息不一致，可能需要重新生成: {[state['llm_list'][i]['MODEL_NAME'] for i in need_retry_indices]}"
        )
        goto = "parse_section_to_python_for_all_models"
    else:
        print("所有模型生成的函数的签名信息一致，可以进行下一步了")
        goto = "generate_test_cases"
    return Command(
        update={
            "is_retrying": len(need_retry_indices) > 0,
            "need_retry_indices": need_retry_indices,
        },
        goto=goto,
    )


# node
def generate_test_cases(state: State) -> dict:
    # TODO: 也可以尝试使用llm来生成
    py_func_params_results = state["py_func_params_results"]
    all_model_test_cases = []
    first_model_py_func_params_results = py_func_params_results[0]
    signature, docstring = (
        first_model_py_func_params_results["signature"],
        first_model_py_func_params_results["docstring"],
    )
    test_cases = []

    for _ in range(state["num_test_case_per_func"]):
        test_case = {}
        for param in signature["params"]:
            param_name = param["name"]
            param_type = param["type"]
            if param_type == "float":
                param_value = random.uniform(0, 100)
            elif param_type == "int":
                param_value = random.randint(0, 100)
            else:
                raise ValueError(f"不支持的参数类型: {param_type}")
            test_case[param_name] = param_value
        test_cases.append(test_case)
    return {"test_cases": test_cases}


# node
def execute_test_cases(state: State):
    """对相同函数的不同模型生成的python代码进行测试用例执行，比较它们的输出结果是否一致"""
    # 先要对不同模型对于同一个函数生成的参数进行判断，如果不一致，则报错，需要重新生成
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
            namespace = {}
            exec(func_code, namespace)
            exec_result = namespace[func_name](**case)
            single_case_results.append(
                {
                    "model_name": parsed_result["model_name"],
                    "func_name": func_name,
                    "input": case,
                    "output": exec_result,
                }
            )
        test_results.append(single_case_results)
    return {"test_results": test_results}


# node
def verify_test_results(
    state: State,
) -> Command[Literal["parse_section_to_python_for_all_models", END]]:
    test_results = state["test_results"]
    need_retry_indices = []
    for i, single_case_results in enumerate(test_results):
        first_model_result = single_case_results[0]
        # first_model_output = single_case_results[0]["output"]
        print(
            f"第{i + 1}个测试用例,模型 {first_model_result['model_name']} 的函数 {first_model_result['func_name']} 的输出结果为 {first_model_result['output']}"
        )
        for single_model_result in single_case_results:
            if single_model_result["output"] != first_model_result["output"]:
                print(
                    f"第{i + 1}个测试用例,模型 {single_model_result['model_name']} 的函数 {single_model_result['func_name']} 的输出结果为 {single_model_result['output']}"
                )
                need_retry_indices.append(range(len(state["llm_list"])))
                return Command(
                    update={
                        "is_retrying": True,
                        "need_retry_indices": need_retry_indices,
                    },
                    goto="parse_section_to_python_for_all_models",
                )
    return Command(
        update={
            "is_retrying": False,
            "need_retry_indices": [],
            "final_python_func": state["parsed_results"][0]["python_func"],
            "final_py_func_params": state["py_func_params_results"][0],
        },
        goto=END,
    )


graph = StateGraph(
    state_schema=State, input_schema=InputSchema, output_schema=OutputSchema
)
graph.add_node(
    "parse_section_to_python",
    parse_section_to_python,
)
graph.add_node(
    "extract_params_from_py_func",
    extract_params_from_py_func,
)

graph.add_node(
    "parse_section_to_python_for_all_models",
    parse_section_to_python_for_all_models,
)
graph.add_node(
    "extract_params_from_py_func_for_all_models",
    extract_params_from_py_func_for_all_models,
)
graph.add_node("assert_same_function_signature", assert_same_function_signature)
graph.add_node(
    "generate_test_cases",
    generate_test_cases,
)
graph.add_node(
    "execute_test_cases",
    execute_test_cases,
)
graph.add_node(
    "verify_test_results",
    verify_test_results,
)
graph.add_edge(START, "parse_section_to_python")
graph.add_edge("parse_section_to_python", "extract_params_from_py_func")
graph.add_edge("extract_params_from_py_func", "parse_section_to_python_for_all_models")
graph.add_edge(
    "parse_section_to_python_for_all_models",
    "extract_params_from_py_func_for_all_models",
)
graph.add_edge(
    "extract_params_from_py_func_for_all_models", "assert_same_function_signature"
)
graph.add_edge("generate_test_cases", "execute_test_cases")
graph.add_edge("execute_test_cases", "verify_test_results")


agent = graph.compile(checkpointer=InMemorySaver())


async def main():
    # test_markdow_path = Path(
    #     "data/规范pdf_非clean/minerU_parser_outputs/GB 50015-2019 建筑给水排水设计标准/full.md"
    # )
    graph_name = "公式解析/公式解析_graph.png"
    graph_png = agent.get_graph(xray=True).draw_mermaid_png()
    save_path = Path(graph_name)
    save_path.write_bytes(graph_png)
    print(f"Graph image saved to: {save_path}")
    config: RunnableConfig = {"configurable": {"thread_id": "test"}}
    latex_section = "1 根据住宅配置的卫生器具给水当量、使用人数、用水定额、使用时数及小时变化系数，可按下式计算出最大用水时卫生器具给水当量平均出流概率：\n\n$$\nU_{\\mathrm{o}} = \\frac{100q_{\\mathrm{L}}mK_{\\mathrm{h}}}{0.2\\cdot N_{\\mathrm{G}}\\cdot T\\cdot 3600} (\\%) \\tag{3.7.5 - 1}\n$$\n\n式中：U。——生活给水管道的最大用水时卫生器具给水当量平均出流概率  $(\\%)$ ；\n\nqL——最高用水日的用水定额，按本标准表3.2.1取用[L/（人·d)];\n\nm——每户用水人数；\n\nKh——小时变化系数，按本标准表3.2.1取用；\n\nNG——每户设置的卫生器具给水当量数；\n\nT——用水时数(h)；\n"
    result = await agent.ainvoke(
        {
            "latex_section": latex_section,
            "llm_list": llm_list,
            "num_test_case_per_func": 2,
        },
        config=config,
    )

    # fork_config = agent.update_state(
    #     config=config,
    #     values=origin_state,
    #     as_node="extract_params_from_py_func_for_all_models",
    # )
    # result = await agent.ainvoke(None, config=fork_config)
    print(result)


if __name__ == "__main__":
    asyncio.run(main())
