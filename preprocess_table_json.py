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

def preprocess_table_json(json_file_path):
  json_path = Path(json_file_path)
  with open(json_path, 'r', encoding='utf-8') as f:
      table_list = json.load(f)
  output_list = []    
  for i,item in enumerate(table_list,start=1):
    item["id"]=i
    if item["table_index"].strip()!="":
      item["entire_table_name"] = f"{item['table_index']} {item['table_name']}".strip() 
    else:
       item["entire_table_name"] = item['table_name'].strip()
    if item["notes"].strip()!="":
       if not item["notes"].startswith("注"):
          item["notes"]= "注："+ item["notes"].strip()
    output_list.append(item)

  with open(json_path, 'w', encoding='utf-8') as f:
     json.dump(output_list,f,ensure_ascii=False, indent=4)  


def preprocess_all_table_json(input_dir):
   input_path = Path(input_dir)
   json_files = list(input_path.glob("*.json"))
   for json_file in tqdm(json_files):
      preprocess_table_json(json_file)

if __name__ == "__main__":
  #  preprocess_table_json('data/规范word_非clean/llm_parser_outputs/建筑防火通用规范GB55037-2022实施指南.json')  
  preprocess_all_table_json("data/规范word_非clean/llm_parser_outputs")
