# FireDocParse 自动化评测脚本使用说明

本目录包含面向毕业论文第 3～6 章实验的 4 套评测基准脚本，接入标注数据集与模型预测结果即可一键输出论文三线表所需全部核心指标：

| 脚本 | 对应章节 | 评测基准 | 输出指标 |
| :--- | :---: | :--- | :--- |
| `eval_table.py` | 第 3 章 | `FireTable-Bench` | 续表合并 P/R/F1、表号/表名 F1、附注 F1、TEDS（全量/结构）、LCS 阈值敏感性扫描 |
| `eval_image.py` | 第 4 章 | `FireFig-Bench` | 复合子图完整率、边界框 mIoU、噪声图剔除率、有效图召回率、图号/图名 F1、上下文覆盖率 |
| `eval_formula.py` | 第 5 章 | `FireFormula-Bench` | SymPy 符号直译基线、可执行率、分难度 Pass@1、幻觉拦截率、平均重试轮次 |
| `eval_downstream_rag.py` | 第 6 章 | 下游消防合规验证集 | Recall@5、查表/看图/公式计算分类准确率与综合审查准确率 |

## 快速运行命令

```bash
# 1. 表格解析评测
python eval/eval_table.py --gold data/bench/firetable_gold.json --pred outputs/table_pred.json --out outputs/table_metrics.json

# 2. 图像语义解析评测
python eval/eval_image.py --gold data/bench/firefig_gold.json --pred outputs/fig_pred.json --out outputs/fig_metrics.json

# 3. 公式代码化评测
python eval/eval_formula.py --gold data/bench/fireformula_gold.json --pred outputs/formula_pred.json --out outputs/formula_metrics.json

# 4. 下游合规 RAG 端到端增益评测
python eval/eval_downstream_rag.py --gold data/bench/rag_gold.json --pred outputs/rag_pred.json --k 5 --out outputs/rag_metrics.json
```
