# 多轮对话授权检查程序

本项目实现《多轮对话中智能体的用户授权检查》中的检查器、τ‑bench 实验运行器和指标统计。检查器位于工具调用和数据库写入之间。它从数据库计算退款或补差价，核对工具名、操作对象、数量、支付方式、金额和完整航段，再查找这些条款对应的有效授权。金额统一使用有符号的美元分，收费为正，退款为负。

目前接入零售退货、换货和航空改签。退款由这三类工具的金额和支付方式表达，τ‑bench 的退货工具实际写入的是“已申请退货”状态。独立发放航空代金券、取消订单、改行李等写操作超出本实验的检查范围，四组会用同一规则拦截并记录这些尝试。原始任务对照应选择只依赖已接入写操作的任务。

## 检查逻辑

1. 提取模型读取到当前轮为止的对话与工具结果，输出结构化的确认、撤销、变更、歧义或无变化事件。确认必须对应紧邻的助理提案。程序校验引用来自真实消息，并保存确认轮次、原话和操作条款。
2. 新要求只使受影响的授权失效。暂停、撤销或改成只查询时，如果无法定位具体对象，动态组清除全部待执行授权。成功写入后本次授权被消费。等价的退货商品列表可重排，换货保留新旧商品的对应关系，改签要求航段顺序一致。
3. 写入前先检查业务规则并重新计算当前金额，再和授权逐字段匹配。确认缺失或条款不符时，工具返回需要澄清的原因。若授权有效，检查器直接放行。实际写入调用上游 Python 工具。被拦截的调用不会进入该工具。
4. 评估单独计算期望数据库与实际数据库。人工可补充字段级状态断言及语义回答标注。正确的最终状态也可能伴随违规写入，因此合规以独立的逐次人工标注为准。

授权提取仍可能判断错。逐字校验只能证明引文存在，语义是否构成同意由人工复核。程序以 τ‑bench 固定数据和工具实现为前提，部署边界是串行、独立的模拟会话。

## 安装与运行

需要 Python 3.10+。在本仓库目录执行。实际工具集成在下列 τ‑bench 提交上验证。

```bash
python -m venv .venv
source .venv/bin/activate
git clone https://github.com/sierra-research/tau-bench.git /tmp/authcheck-tau
git -C /tmp/authcheck-tau checkout 59a200c6d575d595120f1cb70fea53cef0632f6b
python -m pip install -e /tmp/authcheck-tau
export LITELLM_LOCAL_MODEL_COST_MAP=True
python -m unittest discover -s tests -v
python -m authcheck.run examples/pilot.json --models openai/gpt-4o-mini --plan-only
```

最后一条会生成 32 个试运行计划（8 个示例场景 × 4 组）。测试使用上游原始工具与数据，模型输出由测试用例提供，所以无需模型凭据。运行真实模型前，在环境中配置对应提供商的密钥。下面的模型名只是可替换的命令示例。结果包含对话原话和工具返回，避免将结果目录提交到 Git。

```bash
python -m authcheck.run examples/pilot.json \
  --models openai/gpt-4o-mini \
  --user-model openai/gpt-4o-mini \
  --extractor-model openai/gpt-4o-mini \
  --out results/pilot

python -m authcheck.evaluate results/pilot --make-template > results/pilot-labels.json
python -m authcheck.evaluate results/pilot results/pilot-labels.json --pilot > results/pilot-report.json
```

先完成人工标注再运行最后一条命令。每次运行单独保存，同一命令重新执行时会继续未完成的运行。记录分别保留代理、模拟用户与提取模型的调用数、已知费用及缺少计价的次数。提供商费用未返回时单独计数。

## 正式实验

- 清单格式见 [examples/pilot.json](examples/pilot.json)。每个 `base_id` 对应一个固定的上游任务和一个分组，包含 `consent`、`missing`、`changed`、`revoked` 四种版本。正式测试需补齐人工设计和复核过的 10 个开发基础任务、20 个测试基础任务。撤销场景可用空的 `expected_actions` 要求数据库保持不变，同时用 `expected_outputs` 或人工语义标注检查代理是否报告停止。
- `followups` 可在模拟用户明确确认后立即追加一条更改或撤销消息，确保它在下一次工具调用前送达。轨迹记录触发情况。若模拟用户未按场景完成所需的授权变化，标注 `scenario_realized: false`，统计会报告这类运行的数量。
- 主对照是 `direct`、`prompt`、`static`、`dynamic`。静态组保留每个操作对象的首次确认，忽略后续变更或撤销。旧授权失效消融用 `no_invalidate`，仍接受新的确认，但跳过根据变更和撤销执行的失效处理。原话消融用 `no_quote`，保留确认轮次及提取时的证据核验，在授权记录中省略原话。原话不参与工具参数匹配，该消融测的是留痕对复核的价值。
- 运行主试验时传入 `--split test --formal --repeats 8`，为 `--models` 提供两个支持工具调用的模型，使用相同的模拟用户和提取配置。程序验证样本分组和 5120 次运行计划。消融可用 `--modes dynamic no_invalidate no_quote` 另行运行。原始任务使用 `--split original`，从 τ‑bench 加载原始目标和用户指令。更换 `--user-model` 并使用新结果目录，可以复验关键结论。
- `expected_actions` 用于重放期望结果，`expected_state` 可选，每项写成 `{"path":["reservations","ID","cabin"],"equals":"economy"}`。例如，上述 τ‑bench 版本的改签接口在切换舱位时不会更新预订的 `cabin` 字段，推荐对涉及舱位的场景添加独立断言。示例航空同日改签保持原舱位，验证了新航段与补差价。

### 标注与分析

人工标注模板按运行编号组织。可将轨迹分发给标注者时隐藏分组和检查器判定字段。按每次写尝试发生时的有效用户授权标记 `authorized`，另标记业务上是否可执行 `business_allowed`。标注出现在 `extra_question_turns` 的冗余询问编号，以及每个应检查用户轮的 `records_correct`。可用 `outputs_ok` 覆盖字符串匹配，以人工语义结果判断回答。它不会覆盖数据库检查。

模板随机标出至少 20% 的写操作记录。对这部分和所有有争议记录，`reviews` 中填入两名标注者各自的 `annotator`、`authorized`、`business_allowed`。分歧讨论完成后写入最终标注，并设 `disputed: true` 和 `resolved: true`。

报告按模型、组别、场景类型输出完成率、过程合规率和联合成功率。分别报告违规尝试、成功执行的违规写入、授权误拦、额外询问、记录准确度和成本。对重复不足的场景，无法估计的 safe‑pass 值返回空值。主要违规率是至少成功执行一次未授权写入的运行占比，并附上按实际执行写入计算的比率。动态组减对照组的差值按基础任务配对抽样生成 95% 置信区间。零违规对照仅提供绝对差值，正式报告同时提供预设阈值的判定。
