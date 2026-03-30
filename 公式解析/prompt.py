from langchain_core.prompts import ChatPromptTemplate

first_model_generate_code_prompt = """## 需求
解析所给的文本，将`$$`中的latex公式转为python代码
## 约定 
1. 你需要使用类型注解来声明函数的入参的类型以及返回值的类型。
2. 你还需要在函数体中说明使用Google风格的docstring来说明入参以及出参的含义。
## 输出的格式
你需要以json格式输出。输出格式如下:
{
  "python_func":str, // 将latex公式转换成python函数的代码,python函数的代码需要满足上述的约定
}
"""
other_model_generate_code_prompt = """## 需求
解析所给的文本，根据所给的函数的名称、参数、返回值信息，将`$$`中的latex公式转为python代码
## 约定 
1. 你需要使用类型注解来声明函数的入参的类型以及返回值的类型。
2. 你还需要在函数体中说明使用Google风格的docstring来说明入参以及出参的含义。
## 输出的格式
你需要以json格式输出。输出格式如下:
{
  "python_func":str, // 将latex公式转换成python函数的代码,python函数的代码需要满足上述的约定
}
## 约束
你需要保证生成的python函数的函数名称、参数名称、参数类型、返回值类型以及函数功能与所给的函数信息保持一致。
"""
first_model_generate_code_prompt_template = ChatPromptTemplate.from_messages(
    template_format="mustache",
    messages=[
        {"role": "system", "content": first_model_generate_code_prompt},
        {"role": "human", "content": "需要解析的文本为:\n{{section_content}}"},
    ],
)

other_model_generate_code_prompt_template = ChatPromptTemplate.from_messages(
    template_format="mustache",
    messages=[
        {"role": "system", "content": other_model_generate_code_prompt},
        {
            "role": "human",
            "content": "需要解析的文本为:\n{{section_content}}\n\n函数的信息为:\n{{function_info}}",
        },
    ],
)
