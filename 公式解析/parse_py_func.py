import ast
from pprint import pprint
from docstring_parser import parse
import re

def get_func_signature_from_source(func_source: str):
    tree = ast.parse(func_source)

    func_node = None
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            func_node = node
            break

    if func_node is None:
        raise ValueError("没有找到函数定义")

    result = {
        "func_name": func_node.name,
        "params": [],
        "return_type": None,
    }

    args = func_node.args

    # 普通参数
    for arg in args.args:
        result["params"].append(
            {
                "name": arg.arg,
                "type": ast.unparse(arg.annotation) if arg.annotation else None,
            }
        )

    # *args
    if args.vararg:
        result["params"].append(
            {
                "name": "*" + args.vararg.arg,
                "type": ast.unparse(args.vararg.annotation)
                if args.vararg.annotation
                else None,
            }
        )

    # keyword-only 参数
    for arg in args.kwonlyargs:
        result["params"].append(
            {
                "name": arg.arg,
                "type": ast.unparse(arg.annotation) if arg.annotation else None,
            }
        )

    # **kwargs
    if args.kwarg:
        result["params"].append(
            {
                "name": "**" + args.kwarg.arg,
                "type": ast.unparse(args.kwarg.annotation)
                if args.kwarg.annotation
                else None,
            }
        )

    # 返回值类型
    if func_node.returns:
        result["return_type"] = ast.unparse(func_node.returns)

    return result


def parser_docstring(func_source: str):
    tree = ast.parse(func_source)
    docstring = None
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            docstring = ast.get_docstring(node)
            break
    if not docstring:
        return {
            "short_description": "",
            "long_description": "",
            "params": [],
            "returns": {"description": "", "type_name": None},
        }
    result = {}
    structed_docstring = parse(docstring)
    result["short_description"] = structed_docstring.short_description or ""
    result["long_description"] = structed_docstring.long_description or ""
    result["params"] = []
    for param in structed_docstring.params:
        result["params"].append(
            {
                "arg_name": param.arg_name,
                "description": param.description,
                "type_name": param.type_name,
                "default_value": param.default,
                "is_optional": param.is_optional,
            }
        )
    if structed_docstring.returns is not None:
        result["returns"] = {
            "description": structed_docstring.returns.description,
            "type_name": structed_docstring.returns.type_name,
        }
    else:
        result["returns"] = {"description": "", "type_name": None}
    return result


def parse_py_code(func_source: str):
    signature = get_func_signature_from_source(func_source)
    docstring = parser_docstring(func_source)
    return {
        "signature": signature,
        "docstring": docstring,
    }


if __name__ == "__main__":
    
    glm5_func_code = 'def calculate_resistance_coefficient(d_j: float, d_k: float) -> float:\n    """\n    根据公式计算减压孔板的局部阻力系数。\n\n    Args:\n        d_j (float): 管道直径，单位米。\n        d_k (float): 减压孔板孔口直径，单位米。\n\n    Returns:\n        float: 局部阻力系数 ξ。\n\n    Raises:\n        ValueError: 如果输入参数导致分母为零或无效计算。\n    """\n    if d_j == 0:\n        raise ValueError("管道直径 d_j 不能为0")\n    \n    # 计算直径比的平方 (dk/dj)^2\n    ratio_sq = (d_k / d_j) ** 2\n    \n    # 检查分母是否会导致除零错误\n    if ratio_sq == 1.175:\n        raise ValueError("计算无效：分母 (1.175 - dk^2/dj^2) 为零")\n\n    # 计算 dj^2 / dk^2\n    inv_ratio_sq = 1 / ratio_sq\n    \n    # 计算分数部分 (1.1 - dk^2/dj^2) / (1.175 - dk^2/dj^2)\n    numerator = 1.1 - ratio_sq\n    denominator = 1.175 - ratio_sq\n    fraction = numerator / denominator\n    \n    # 计算括号内的值: 1.75 * (dj^2/dk^2) * fraction - 1\n    inner_value = 1.75 * inv_ratio_sq * fraction - 1\n    \n    # 计算最终结果的平方\n    xi = inner_value ** 2\n    \n    return xi'

    gemini3_flash_func_code = 'def calculate_pressure_reduction_coefficient(d_j: float, d_k: float) -> float:\n    """\n    计算减压孔板的局部阻力系数 zeta (ξ)。\n\n    Args:\n        d_j (float): 管道直径 (m)。\n        d_k (float): 减压孔板的孔口直径 (m)。\n\n    Returns:\n        float: 局部阻力系数 zeta (ξ)。\n    """\n    # 计算中间项 d_k^2 / d_j^2\n    ratio_sq = (d_k ** 2) / (d_j ** 2)\n    \n    # 计算分子和分母部分\n    numerator = 1.1 - ratio_sq\n    denominator = 1.175 - ratio_sq\n    \n    # 计算括号内的完整表达式\n    # 1.75 * (d_j^2 / d_k^2) 是 ratio_sq 的倒数\n    inner_val = 1.75 * (1 / ratio_sq) * (numerator / denominator) - 1\n    \n    # 返回平方值\n    return float(inner_val ** 2)'
    pprint(parse_py_code(glm5_func_code))
    pprint(parse_py_code(gemini3_flash_func_code))
