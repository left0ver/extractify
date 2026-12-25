# from sympy.parsing.latex import parse_latex
# from sympy import lambdify
# import numpy as np

# # 1. 定义标准差正态分布的 LaTeX 公式字符串
# latex_str = r"\frac{1}{\sqrt{2\pi}} e^{-\frac{x^2}{2}}"

# # 2. 将 LaTeX 解析为 SymPy 符号表达式
# expr = parse_latex(latex_str)
# print(f"解析出的符号表达式: {expr}")

# # 3. 提取公式中的变量 (这里提取出 x)
# x = list(expr.free_symbols)[0]

# # 4. 将表达式转换为可执行的 Python 函数，并指定使用 numpy 作为计算后端
# py_func = lambdify(x, expr, modules="numpy")

# # 5. 调用生成的 Python 函数 (可以直接传入 Numpy 数组)
# result = py_func(np.array([0.0, 1.0, 2.0]))
# print(f"计算结果: {result}")

from sympy.parsing.latex import parse_latex
from sympy import lambdify
import sympy as sp

x = sp.symbols('x')
expr = parse_latex(r"\sin(x) + x^2")
x = list(expr.free_symbols)[0]
f = lambdify(x, expr, "numpy")

print(f(2.0))
