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

generate_test_cases_prompt = """## 需求
你是一位建筑消防与给排水工程数值测试专家。请根据给定的公式条款文本、Python 函数签名及参数物理含义（docstring），生成 {{num_test_cases}} 组**合法且覆盖典型工程工况与有效边界条件**的测试用例输入。
## 约束
1. 必须严格遵守每个参数的名称与数据类型（float / int 等）。
2. 所有取值必须满足物理意义与数学定义域（例如管道直径大于 0、避免分母为零、避免负数开方等）。
3. 尽可能涵盖常规工况值与接近合法边界的取值，以检验公式实现的数值准确性。
## 输出格式
请以 JSON 格式返回，不要输出额外解释：
```json
{
  "test_cases": [
    {"param1": 1.0, "param2": 2.0}
  ]
}
```
"""

generate_test_cases_prompt_template = ChatPromptTemplate.from_messages(
    template_format="mustache",
    messages=[
        {"role": "system", "content": generate_test_cases_prompt},
        {
            "role": "human",
            "content": "公式条款文本:\n{{section_content}}\n\n函数签名:\n{{signature}}\n\n参数物理含义:\n{{docstring}}",
        },
    ],
)
