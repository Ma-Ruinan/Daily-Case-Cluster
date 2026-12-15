# Daily-Case-Cluster

读取每日 MobileWork 导出的用户输入，按任务意图归类，在各类别内聚类，并导出 Excel。

## 运行

需要 Python 3.11 或更新版本。在项目目录安装并运行。

```powershell
python -m pip install .
daily-case-cluster "D:\dailydata\20261210"
```

输入可以是包含 input_values1.csv 的日目录，也可以直接指定 CSV 路径。默认将结果写回 CSV 所在目录。目录名为八位日期时，例如 20261210，输出名为 Daily-Case-Cluster-20261210.xlsx。使用 --output 可以指定其他 XLSX 路径。每次处理一个文件，输出路径应尚不存在。

error_spans.csv 不参与用户意图聚类。输出的请求时间取自入选源记录的 start_time，保留导出的时间格式。

## 归类和聚类

- 会话根输入和带用户消息 ID 的模型输入是提取候选。过滤工具调用、识别出的系统续跑、记忆汇总和后台执行。用同一 trace 或同一会话的相同消息 ID 合并重复记录。用户主动发送的续接指令属于「会话控制与续接」。
- 默认分类包含 23 个业务类别及「其他」。可以复制 daily_case_cluster/categories.json，调整类别名称、动作匹配规则、辅助词、技能映射和模板规则，再用 --config 指定这份 JSON。类别规则的定义顺序用于同分时的选择。
- 从聚类特征中清理日志附注和易变参数。已识别的区县经营明细问答按问题模板归并特征，保留每次有效请求和导出的原始正文。类内按字符片段构建 TF-IDF 向量，通过加权 K-means 分簇。大类使用固定随机种子抽样拟合中心，再为全部有效请求分配簇。簇 ID 在当前工作簿的单个类别内有效。

## Excel

总览 Sheet 有各类别请求数、占全部有效用户请求的比例，以及过滤和去重统计。每个类别占一个 Sheet，包含 trace_id、session_id、res.user.name、请求时间、input_value、簇 ID 六列。Excel 原样保留 CSV 中已有的正文及导出截断标记。
