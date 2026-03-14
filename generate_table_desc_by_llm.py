import json
import os
import re
from pathlib import Path

import json_repair
from dotenv import load_dotenv
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import (
    ChatPromptTemplate,
)
from langchain_openai import ChatOpenAI

from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
    wait_fixed,
)
from termcolor import colored
from tqdm import tqdm

from convert_docx2html import convert_docx_to_html

load_dotenv()


table_desc_prompt_template = """假如你是一个消防AI助手,你需要根据我提供的有关消防的规范的html格式的表格,这个表格会被用来判断用户上传的建筑文档是否符合消防的相关规范，你需要根据表的表头,结合表名以及附注的内容,将所给表格转化为自然语言,以便AI根据自然语言来判断用户上传的建筑文档是否符合消防的规范。

##输出格式
你需要以json格式输出结果,你不需要输出多余的其他内容.
具体的输出格式：
```json
{
  table_desc: ["content1","content2"] # list的每一项即是你将表格的某一行转为的自然语言描述
}
```

## 提示
1. 并不一定每个表格都有表名,有些表名可能为空
2. 并不一定每个表格都有附注内容,有些附注内容可能为空

## 表名
{{table_name}}

## 表格的附注内容
{{notes}}

## 消防规范的表格
{{table_html_code}}
"""


table_summary_prompt_template = """假如你是一个消防AI助手,你需要根据我提供的有关消防的规范的html格式的表格,这个表格会被用来判断用户上传的建筑文档是否符合消防的相关规范，你需要根据表名以及表格的内容,对该表格的内容进行总结,

##输出格式
你需要以json格式输出结果,你不需要输出多余的其他内容.
具体的输出格式：
```json
{
  summary: str  #对于这个表格内容的总结
}
```

## 表名
{{table_name}}

## 消防规范的表格
{{table_html_code}}
"""


# @retry(stop=stop_after_attempt(10))

@retry(retry=retry_if_exception_type(OutputParserException))
def generate_table_desc_by_llm(table_json_file):
    table_json_path = Path(table_json_file)

    gemini_llm = ChatOpenAI(
        # model="【官方高速率-2💰】gemini-2.5-pro",
        # model ="【高速-穿甲破限-4💰】gemini-2.5-pro",
        # model="【官方高速率-2💰】gemini-2.5-flash",
        model="【官方高速率-4💰】gemini-3-pro",
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=os.environ["OPENAI_BASE_URL"],
        # streaming=True
        # temperature=0.0,
        # reasoning_effort ="low", # medium
        # timeout= 2000,
        # extra_body= {
        #     ""}
    )

    my_gemini = ChatOpenAI(
        model="gemini-2.5-pro",
        api_key=os.environ["GEMINI_API_KEY"],
        base_url=os.environ["GEMINI_BASE_URL"],
        # temperature=0.0,
        # timeout= 2000,
    )

    deepseek_llm = ChatOpenAI(
        model="deepseek-ai/DeepSeek-R1",
        api_key=os.environ["DEEPSEEK_API_KEY"],
        base_url=os.environ["DEEPSEEK_BASE_URL"],
        # temperature=0.0,
        # timeout=2000,
    )

    krypto_llm = ChatOpenAI(
        # model="gemini-2.5-pro",
        model="gemini-2.5-pro-c",
        # model="gemini-2.5-pro-token",
        api_key=os.environ["KRYPTO_API_KEY"],
        base_url=os.environ["KRYPTO_BASE_URL"],
    )
    llm = deepseek_llm
    prompt = ChatPromptTemplate.from_template(
        table_desc_prompt_template, template_format="mustache"
    )
    parser = JsonOutputParser()
    chain = prompt | llm
    save_file_path = (
        table_json_path.parent / "table_desc" / f"{table_json_path.stem}_desc.json"
    )
    if not save_file_path.parent.exists():
        os.mkdir(save_file_path.parent)

    if save_file_path.exists():
        with open(save_file_path, "r", encoding="utf-8") as f:
            table_list = json.load(f)
    else:
        with open(table_json_path, "r", encoding="utf-8") as f:
            table_list = json.load(f)
    pattern = r"<think>.*?</think>"

    for i, item in enumerate(tqdm(table_list)):
        if "table_desc" in item:
            continue
        # 没有编号的表不生成描述
        if item["table_index"].strip() == "":
            continue
        table_name = item["table_name"]
        table_html_code = (
            item["html_optimized"]
            if ("html_optimized" in item and item["html_optimized"] != "")
            else item["html"]
        )
        table_notes = item["notes"]

        res = chain.invoke(
            {
                "table_html_code": table_html_code,
                "notes": table_notes,
                "table_name": table_name,
            }
        ).content
        # 提取出生成的json部分的内容
        res = re.sub(pattern, "", res, flags=re.DOTALL).strip()
        res = json_repair.repair_json(res)
        table_desc_list = parser.parse(res)["table_desc"]
        # 去除掉中间的空格
        table_desc_list = [desc.replace(" ", "") for desc in table_desc_list]

        table_list[i]["table_desc"] = table_desc_list

        with open(save_file_path, "w", encoding="utf-8") as f:
            json.dump(table_list, f, ensure_ascii=False, indent=4)


@retry(retry=retry_if_exception_type(OutputParserException))
def generate_summary_by_llm(table_json_file):
    table_json_path = Path(table_json_file)

    gemini_llm = ChatOpenAI(
        # model="【官方高速率-2💰】gemini-2.5-pro",
        # model ="【高速-穿甲破限-4💰】gemini-2.5-pro",
        # model="【官方高速率-2💰】gemini-2.5-flash",
        model="【官方高速率-4💰】gemini-3-pro",
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=os.environ["OPENAI_BASE_URL"],
        # streaming=True
        # temperature=0.0,
        # reasoning_effort ="low", # medium
        # timeout= 2000,
        # extra_body= {
        #     ""}
    )

    my_gemini = ChatOpenAI(
        model="gemini-2.5-pro",
        api_key=os.environ["GEMINI_API_KEY"],
        base_url=os.environ["GEMINI_BASE_URL"],
        # temperature=0.0,
        # timeout= 2000,
    )

    deepseek_llm = ChatOpenAI(
        model="deepseek-ai/DeepSeek-R1",
        api_key=os.environ["DEEPSEEK_API_KEY"],
        base_url=os.environ["DEEPSEEK_BASE_URL"],
        # temperature=0.0,
        # timeout=2000,
    )

    krypto_llm = ChatOpenAI(
        # model="gemini-2.5-pro",
        model="gemini-2.5-pro-c",
        # model="gemini-2.5-pro-token",
        api_key=os.environ["KRYPTO_API_KEY"],
        base_url=os.environ["KRYPTO_BASE_URL"],
    )
    llm = deepseek_llm
    prompt = ChatPromptTemplate.from_template(
        table_summary_prompt_template, template_format="mustache"
    )
    parser = JsonOutputParser()
    chain = prompt | llm
    save_file_path = (
        table_json_path.parent / "table_desc" / f"{table_json_path.stem}_desc.json"
    )
    if save_file_path.exists():
        with open(save_file_path, "r", encoding="utf-8") as f:
            table_list = json.load(f)
    else:
        with open(table_json_path, "r", encoding="utf-8") as f:
            table_list = json.load(f)
    pattern = r"<think>.*?</think>"

    for i, item in enumerate(tqdm(table_list)):
        if "summary" in item:
            continue
        # 没有编号的表不生成描述
        if item["table_index"].strip() == "" or item["table_name"].strip() == "":
            print(
                colored(
                    f"{table_json_file}的第{i}个item没有table_index或table_name,跳过此项",
                    "red",
                )
            )
            continue
        table_name = item["table_name"]
        table_html_code = (
            item["html_optimized"]
            if ("html_optimized" in item and item["html_optimized"] != "")
            else item["html"]
        )

        res = chain.invoke(
            {
                "table_html_code": table_html_code,
                "table_name": table_name,
            }
        ).content
        # 提取出生成的json部分的内容
        res = re.sub(pattern, "", res, flags=re.DOTALL).strip()
        res = json_repair.repair_json(res)
        table_summary = parser.parse(res)["summary"]

        table_list[i]["summary"] = table_summary

        with open(save_file_path, "w", encoding="utf-8") as f:
            json.dump(table_list, f, ensure_ascii=False, indent=4)


def generate_table_desc_for_all(data_dir):
    # data_dir = Path("data/规范word_非clean/llm_parser_outputs")
    data_dir = Path(data_dir)
    table_json_files = list(data_dir.glob("*.json"))
    unprocessed_table_files = []
    for table_json_file in table_json_files:
        table_json_file = Path(table_json_file)
        save_json_file = (
            table_json_file.parent / "table_desc" / f"{table_json_file.stem}_desc.json"
        )
        # 如果save文件存在
        if save_json_file.exists():
            with open(save_json_file, "r", encoding="utf-8") as f:
                table_list = json.load(f)
        else:
            with open(table_json_file, "r", encoding="utf-8") as f:
                table_list = json.load(f)
        for item in table_list:
            # 没有全部生成
            if "table_desc" not in item or "summary" not in item:
                unprocessed_table_files.append(table_json_file)
                break


    for table_json_file in tqdm(unprocessed_table_files):
        print(f"正在生成summary,processing file: {table_json_file}")
        generate_summary_by_llm(table_json_file)
        print(f"正在生成table_desc,processing file: {table_json_file}")
        generate_table_desc_by_llm(table_json_file)


if __name__ == "__main__":
    # table_json_file = "data/规范word_非clean/llm_parser_outputs/建筑防火通用规范GB55037-2022实施指南.json"
    # generate_table_by_llm(table_json_file)
    data_dir = "data/规范word_clean/reg_llm_parser_outputs_new_version/merged_json"
    generate_table_desc_for_all(data_dir)
