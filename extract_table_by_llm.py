import json
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.output_parsers import JsonOutputParser,StrOutputParser
from langchain_core.prompts import (
    ChatPromptTemplate,
)
from langchain_openai import ChatOpenAI
from tqdm import tqdm

from convert_docx2html import convert_docx_to_html
import re
import json_repair
from tenacity import retry, stop_after_attempt, wait_fixed, wait_exponential, retry_if_exception_type
load_dotenv()

@retry(stop=stop_after_attempt(10))
def extract_table_by_llm(docx_file_path_str: str):
    extract_prompt = """假设你是一个消防AI助手,我会给你一段html代码,你需要从中提取出所有表格的内容，以及其表名、表的编号和表格下方与该表相关的注的内容，你不需要改变原文的内容，按原文中的内容原封不动地提取即可。请注意,原文中有些表格是续表,你需要将续表和原表的内容合并为一个表。请注意,请将结果以下方的JSON格式返回,不需要输出其他多余的内容
## 输出格式
```json
[
  {
    "table_name": str, #表格名称,如果没有则为空字符串
    "table_index": str, #表格编号,例如表3.1.2,如果没有则为空字符串
    "html": str, #表格的HTML代码
    "notes": str, #表格的注的内容,如果没有注则为空字符串
  },
]
```  
## 所给的html代码
{{html_content}}  
"""

    prompt_template = ChatPromptTemplate.from_template(
        extract_prompt, template_format="mustache"
    )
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
        timeout= 2000,
        
    )
   
    krypto_llm = ChatOpenAI(
        # model="gemini-2.5-pro",
        model="gemini-2.5-pro-c",
        # model="gemini-2.5-pro-token",
        api_key=os.environ["KRYPTO_API_KEY"],
        base_url=os.environ["KRYPTO_BASE_URL"],
    )
    llm = krypto_llm
    json_parser = JsonOutputParser()
    str_parser = StrOutputParser()

    # docx_file_path_str = "data/规范word_非clean/GB 50151-2010 泡沫灭火系统设计规范.docx"
    docx_file_path = Path(docx_file_path_str)
    save_path_prefix = Path(
        docx_file_path.parent, "llm_parser_outputs", docx_file_path.stem
    )
    html_save_path = save_path_prefix.with_suffix(".html")
    extracted_json_path = save_path_prefix.with_suffix(".json")

    html_content,split_points = convert_docx_to_html(docx_file_path, html_save_path,is_insert_style=False)
    split_points.insert(0,0)
    split_points.append(len(html_content))
    # chain = prompt_template | llm  | json_parser


    # res= chain.invoke({"html_content": html_content})
    # json.dump(
    #     res,
    #     open(extracted_json_path, "w", encoding="utf-8"),
    #     ensure_ascii=False,
    #     indent=4,
    # )


    id = 1
    json_obj= []
    for i in range(len(split_points)-1):
        spilt_html_content = html_content[split_points[i]:split_points[i+1]]
        print(111)
        # res =chain.invoke({"html_content": spilt_html_content}).text
        # res = chain.with_retry().invoke({"html_content": spilt_html_content})
        # json_obj.extend(res)
        # print(res,flush=True)
        # match = re.search(r"```json\s*(.*?)\s*```", res, re.DOTALL)
        # if match:
        #     json_str = match.group(1)       
        #     json_obj.extend(json_repair.loads(json_str))
        # else:
        #       raise  Exception("No JSON found in the LLM response.") 

        # for item in json_obj:
        #     item["id"] = id
        #     id+=1
        #     item["entire_table_name"] = f"{item['table_index']} {item['table_name']}"
        #     if item["notes"].strip() != "":
        #         item["notes"] = "注：" + item["notes"]
        # print(json_obj)
    # json.dump(
    #     json_obj,
    #     open(extracted_json_path, "w", encoding="utf-8"),
    #     ensure_ascii=False,
    #     indent=4,
    # )
    # res=""
    # for chunk in  chain.stream({"html_content": html_content}):
    #     res+= chunk
    #     print(chunk,end= "",flush=True)
    # match = re.search(r"```json\s*(.*?)\s*```", res, re.DOTALL)    
    # if match:
    #     json_str = match.group(1)       
    #     res =json_repair.loads(json_str)
    # else:
    #       print(res)
    #       raise  Exception("No JSON found in the LLM response.可能截断了") 


def extract_all_table():
    data_dir = Path("data/规范word_非clean")
    all_docx_files = list(data_dir.glob("**/*.docx"))
    unprocessed_docx_files = []
    for docx_path in all_docx_files:
        prefix_path = Path(docx_path.parent, "llm_parser_outputs", docx_path.stem)
        json_path = prefix_path.with_suffix(".json")
        if json_path.exists():
            print(f"Skipping already processed file: {docx_path}",flush=True)
            continue
        unprocessed_docx_files.append(docx_path)

    for docx_file in tqdm(unprocessed_docx_files):
        print(f"Processing file: {docx_file}",flush=True)
        extract_table_by_llm(str(docx_file))
        break


if __name__ == "__main__":
    extract_all_table()
