# Agent 与 LangGraph 学习笔记

> 配套代码：`services/agent_service.py`、`eval/run_agent_eval.py`
> 阅读方式：每个小节先看「为什么需要」，再看「代码怎么写」，最后看「踩过的坑」。

---

## 0. 全景：一次 agent-qa 请求到底发生了什么

```
HTTP GET /papers/15/agent-qa?query=...&session_id=test_001
        │
        ▼
routers/paper.py     ← 校验论文是否存在、构造 PaperAgent
        │
        ▼
PaperAgent.run()     ← 组装 initial_state + thread_id，调 app.invoke()
        │
        ▼
┌─────────────────────────── LangGraph 引擎 ───────────────────────────┐
│                                                                       │
│  START → thought ──(条件边)──┬── tool ──(回边)──┐                     │
│              ▲               │                  │                     │
│              └───────────────┴──────────────────┘                     │
│                              │                                        │
│                              ├── generate → reflection ──(条件边)──┐   │
│                              │                        ▲            │   │
│                              │                        └── rewrite ─┘   │
│                              └── force_end → END                      │
│                                                                       │
│  每一步执行完，Checkpoint 把完整 state 存一份快照（键 = thread_id）    │
└───────────────────────────────────────────────────────────────────────┘
        │
        ▼
返回 final_answer + reflection + trace
```

关键认知：**你写的不是"流程"，而是"每个环节做什么 + 什么条件下走向哪"**。流程由引擎按图执行。

---

## 1. State：所有节点共享的一块黑板

### 为什么需要它

手写版里，Agent 的运行信息散落在各处：

```python
# 手写版的典型写法
history = ""            # 对话历史，字符串
step = 0                # 第几步
tool_result = ""        # 工具结果
while step < 4:
    ...
```

问题有三个：

1. **没有结构**：`history` 是字符串，想拿"上一轮的工具结果"只能靠字符串拼接和正则
2. **无法持久化**：想存下会话状态，得自己序列化整个函数作用域的变量
3. **无法观测**：跑完只剩一个字符串，中间走了几步、调了几次工具全丢了

LangGraph 的答案是：**把所有运行信息收进一个结构化字典，所有节点读写同一份**。这份字典就叫 State。

### 代码怎么写

```python
class PaperAgentState(TypedDict):
    """TypedDict：运行时就是个普通 dict，只提供类型提示，零运行时开销"""
    messages: Annotated[list, add_messages]  # 对话历史
    paper_id: int
    query: str
    step_count: int
    max_steps: int
    tool_name: str
    tool_input: str
    tool_result: str
    draft_answer: str
    reflect_pass: bool
    reflect_times: int
    max_reflect: int
    final_answer: str
    reflection_detail: str
    tool_calls_log: list
```

### 为什么 `messages` 要套一层 `Annotated[list, add_messages]`

这是全篇最重要的一处设计，值得掰开讲。

节点返回的不是"新状态"，而是**增量**：

```python
def _tool_node(self, state) -> dict:
    return {"tool_result": observation}   # 只返回改动的字段
```

引擎拿到这个 dict 后，要把它**合并**进全局状态。合并规则是什么？框架给每种类型一个默认 reducer：

| 字段类型 | 默认合并方式 | 后果 |
|---|---|---|
| 普通类型（int/str/bool） | 新值覆盖旧值 | 符合直觉 |
| list | **整体覆盖** | 危险 |

所以如果 `messages` 写成普通的 `list`，那么工具节点返回 `{"messages": [new_msg]}` 时，**整个对话历史会被这一条消息覆盖掉**，前面几轮全没了。

`add_messages` 就是一个自定义 reducer，作用是把新消息**追加**到列表尾部（并且会按 message id 去重、更新同 id 消息）。

```python
messages: Annotated[list, add_messages]
#                  ↑类型   ↑合并函数
```

记忆口诀：**`Annotated[类型, 合并函数]` = 给这个字段装一个 reducer**。要累加的字段就装，要覆盖的字段不装。

### 每个字段谁写、谁读

设计 State 时最该问的是"这个字段的生命周期归谁管"：

| 字段 | 写入者 | 读取者 | 作用 |
|---|---|---|---|
| `messages` | 所有节点（追加） | thought 节点 | 多轮上下文 |
| `query` | `run()` 初始化 | thought、reflection | 本轮问题 |
| `step_count` | thought（每步 +1） | 路由函数 | 防死循环 |
| `max_steps` | `run()` 初始化 | 路由函数 | 上限值 |
| `tool_name` / `tool_input` | thought | tool 节点 | 传递调用参数 |
| `tool_result` | tool | 无人读（仅进 messages） | 观测留痕 |
| `draft_answer` | thought | generate、路由函数 | 判断"该出答案了" |
| `final_answer` | generate | reflection、`run()` | 待质检/最终输出 |
| `reflect_times` | reflection | 路由函数 | 防无限重写 |
| `tool_calls_log` | thought（追加） | 评测脚本 | 观测工具调用 |

### 踩过的坑：Checkpoint 会让旧字段"活过来"

接入 Checkpoint 后，第二轮请求的 State 不是从零开始，而是**继承上一轮的完整快照**。

如果 `initial_state` 里不显式清空 `draft_answer`：

```python
# 第二轮开始时的状态（错误示范）
{
    "draft_answer": "SASRec 用的是二元交叉熵",   # ← 上一轮遗留！
    "query": "那优化器呢"                          # ← 本轮新问题
}
```

thought 节点调完工具，路由函数 `_route_after_thought` 一看 `draft_answer` 有值，直接判定"该出答案了"→ 跳 generate → **把上一轮的答案原样吐出来**。

所以 `run()` 里必须显式重置：

```python
initial_state = {
    "query": query,
    "messages": [],
    "step_count": 0,
    "reflect_times": 0,
    "reflect_pass": False,
    "draft_answer": "",      # 必须清
    "tool_name": "",         # 必须清
    "tool_input": "",        # 必须清
    "tool_result": "",       # 必须清
    "tool_calls_log": []     # 必须清
}
```

**原则：凡是"本轮中间产物"性质的字段，每轮开始必须清空。** 只有 `messages` 是要跨轮累积的。

---

## 2. Node：一个节点只干一件事

### 为什么需要它

手写版里最典型的烂结构：

```python
while step < 4:
    thought = call_llm(...)        # 想
    if "Final Answer" in thought:   # 解析
        return extract(thought)
    action, inp = parse(thought)    # 判断
    result = call_tool(action, inp) # 执行
    history += result               # 拼历史
```

想、解析、判断、执行、拼历史——五件事揉在一个循环里。改任何一件都得动这个循环，测任何一个都得跑全流程。

LangGraph 的约束是：**一个节点 = 一个函数 = 一个职责**，签名固定为 `state -> dict`。

### 代码怎么写

```python
def _tool_node(self, state: PaperAgentState) -> dict:
    """
    职责：拿到 thought 节点准备好的 tool_name / tool_input，执行，把结果写回 state。
    不负责判断该不该调、也不负责解析应该是哪个工具。
    """
    tool_name = state.get("tool_name", "")
    tool_input = state.get("tool_input", "")

    if tool_name not in self.tools:
        observation = f"错误：不存在工具「{tool_name}」"
    else:
        observation = self.tools[tool_name]["func"](tool_input)

    return {
        "tool_result": observation,
        "messages": [AIMessage(content=f"Observation: {observation}")]
        # ↑ 把工具结果也追加进对话历史，这样下一轮 thought 能"看到"观测结果
    }
```

### 三条硬规矩

1. **只返回自己改的字段**，不要 `return state`。返回完整 state 会覆盖别人的改动，而且会让 reducer 失效。
2. **副作用只发生在节点内部**（调 LLM、查 FAISS、读数据库）。路由函数里不许有副作用。
3. **节点要能单独测试**。构造一个假的 state 传进去，看返回的 dict 对不对，不用起整个图。

### 一个细节：为什么工具结果要同时写两个地方

```python
return {
    "tool_result": observation,                        # 给状态留痕
    "messages": [AIMessage(content=f"Observation: {observation}")]  # 给 LLM 看
}
```

因为 `tool_result` 是给**代码**读的（虽然当前没用到），`messages` 是给**模型**读的。thought 节点拼 prompt 时用的是 `state["messages"]`，所以观测结果必须进 messages，否则下一轮模型根本不知道工具返回了什么。

---

## 3. Edge：流程从代码里搬到了图上

### 两种边

```python
# 普通边：一定会走
workflow.add_edge("tool", "thought")

# 条件边：看路由函数的返回值决定去哪
workflow.add_conditional_edges(
    "thought",              # 从哪个节点出发
    self._route_after_thought,   # 路由函数：读 state，返回一个字符串
    {
        "tool": "tool",         # 返回 "tool" → 去 tool 节点
        "generate": "generate",
        "force_end": "force_end",
        "thought": "thought"    # 自环：回到自己
    }
)
```

那个字典是**返回值 → 目标节点**的映射表。第三个参数不写也行（返回值直接当节点名），写出来是为了可读。

### 路由函数为什么必须是纯函数

```python
def _route_after_thought(self, state) -> str:
    if state.get("draft_answer"):        # ① 有答案了 → 该出结果
        return "generate"
    if state["step_count"] >= state["max_steps"]:   # ② 步数超限 → 兜底
        return "force_end"
    if state.get("tool_name") and state["tool_name"] in self.tools:
        return "tool"                    # ③ 有合法工具 → 去执行
    return "thought"                     # ④ 啥都没有 → 回去重想
```

它只读 state、只返回字符串。为什么不能在这里调 LLM？因为**路由函数可能被执行多次、可能被用于调试追踪**，一旦有副作用，重放就不一致了。

### 判断顺序是有讲究的

`draft_answer` 的判断放在最前面，意味着**只要模型给出了答案，就不管步数超没超，直接出结果**。如果顺序反过来（先判步数），可能出现"已经有答案但因为步数到顶被强制失败"的荒谬情况。

这类"判断顺序"问题，是条件边写错的高频来源。

### 分支④的价值：自环兜底

thought 节点解析失败时（模型没按格式输出），它返回 `tool_name=""`、`tool_result="输出格式错误..."`。路由函数走到④，返回 `"thought"` 回到自己，等于**重试一次**。

但自环必须有闸，否则模型一直输出错误格式就会无限循环。闸就是 `step_count`——每次进 thought 都 +1，到 4 强制 `force_end`。

**图里每个环都必须有一个出口条件，这是 LangGraph 和所有状态机的铁律。**

---

## 4. ReAct：其实就是图上的一条回边

### ReAct 是什么

论文里的 ReAct = **Rea**soning + **Act**ing，交替进行：

```
Thought（我该查什么）
  → Action（调工具）
    → Observation（工具返回）
      → Thought（基于返回再想）
        → ... → Final Answer
```

### 在你的代码里怎么对应

| ReAct 环节 | 你的实现 |
|---|---|
| Thought | `_thought_node` 调 LLM，输出 `Action / Action Input` 或 `Final Answer` |
| Action | 路由函数返回 `"tool"` |
| Action 执行 | `_tool_node` 调 `hybrid_search` / `rag_answer` |
| Observation | `_tool_node` 把结果写进 `messages` |
| 回到 Thought | `add_edge("tool", "thought")` ← **这条普通边就是循环本体** |
| Final Answer | thought 直接输出 `Final Answer`，路由到 `generate` |

**手写版的 `while` 循环，在 LangGraph 里被拆成了两样东西**：
- 循环的"体" → 节点
- 循环的"跳回" → 回边
- 循环的"退出条件" → 条件边 + 步数上限

### 为什么这么拆更好

手写版想加一个"如果检索结果为空，改用第二个工具"的分支，得在主循环里插 if。LangGraph 里只需要：thought 节点多输出一种工具名，路由映射表多一个键。**循环体本身不动**。

这就是"声明式"的实际收益——不是炫技，是真的少改代码。

---

## 5. Reflection：为什么要有，代价是什么

### 为什么需要

LLM 一次生成不可靠，尤其是**忠实度**：它可能把论文里没写的东西补进去（幻觉），可能只答了问题的一半。让另一个 LLM 调用扮演"质检员"去挑错，比让同一个 prompt 一次到位更稳。

### 两种模式，你用的是哪种

| 模式 | 做法 | 优点 | 缺点 |
|---|---|---|---|
| 生成中反思（Reflexion） | 每一步都检查，边做边改 | 早发现早修正 | 调用次数翻倍 |
| 终局反思（你用的） | 全部做完再检查一次 | 成本可控 | 只能事后修正 |

你的图：

```
generate → reflection → 合格 → END
                    ↘ 不合格 → thought（重写）→ generate → reflection → ...
```

### 关键代码

```python
def _reflection_node(self, state) -> dict:
    reflect_times = state.get("reflect_times", 0) + 1   # 计数 +1
    draft = state["final_answer"]                       # 质检对象
    query = state["query"]

    result = chat_with_llm(reflect_prompt, system_prompt="你是严谨的答案质检员")
    is_pass = "合格" in result and "不合格" not in result
    #        ↑ 注意这个判断：先判"不合格"是否出现，避免"不合格"里包含"合格"导致误判
    return {
        "reflect_pass": is_pass,
        "reflect_times": reflect_times,
        "reflection_detail": result
    }
```

`"合格" in result and "不合格" not in result` 这个写法要留意：中文里"不合格"包含"合格"两个字，如果只写 `"合格" in result`，那么质检员说"不合格"时会被判成通过。这是字符串匹配做布尔判断的典型坑。

### 为什么重写能生效：draft_answer 被覆盖了

rewrite 回到 thought 节点后，thought 会重新调 LLM，重新产出 `draft_answer`（这次带着质检员的意见），然后 generate 节点执行 `final_answer = draft_answer` —— **覆盖掉上一次的答案**。reflection 再检查一次新的 `final_answer`。

这套链路能转起来，靠的就是"每轮覆盖同名键"。

---

## 6. 那个 bug：`max_reflect_times = 1` 让重写成了死代码

这是整个项目里最值得复盘的 bug，因为它**代码能跑、结果看着正常、日志也不报错**。

### 表面现象

```
反思通过率 = 0.72      ← 有 7 条被判不合格
任务完成率 = 1.00      ← 但 25 条全部正常输出了
```

矛盾就在这里：被判"不合格"的答案，凭什么原样输出？

### 追代码

```python
def _route_after_reflect(self, state) -> str:
    if state.get("reflect_pass", False):
        return "pass"                                        # 检①：通过了，输出
    if state["reflect_times"] >= state["max_reflect"]:
        logger.warning("达到最大反思次数，强制输出")
        return "pass"                                        # 检②：次数到顶，放行
    return "rewrite"                                         # 检③：还能改，回去重写
```

再看计数从哪来：

```python
reflect_times = state.get("reflect_times", 0) + 1   # 0 → 1
```

代入 `max_reflect = 1`：

```
第一次质检不通过（reflect_pass = False）
  → 检① 不成立
  → 检② 1 >= 1 成立 → 返回 "pass"
  → 直接输出不合格的答案，重写分支根本没走到
```

### 根因

**语义错位**：`max_reflect = 1` 的字面意思是"最多反思 1 次"，但在"质检失败才计数"的语义下，1 次质检刚好用完配额，没有余量留给重写。

要允许"一次重写"，配额必须是 2：第一次质检（用掉 1）→ 重写 → 第二次质检（用掉 2）→ 不管结果都放行。

### 修复与验证

```python
self.max_reflect_times = 2
```

重跑后：

| 版本 | 反思一次通过率 | 平均步数 | 平均耗时 |
|---|---|---|---|
| `max_reflect=1`（仅检测，无重写） | 0.72 | 2.16 | 5.44s |
| `max_reflect=2`（检测 + 一次重写） | 0.88 | 2.24 | 5.90s |

**教训：配置项的数字要和它的语义对齐。"最多 N 次"和"最多 N 次失败"差一个数量级。** 这类 bug 不看数据发现不了，因为程序永远不报错。

---

## 7. Checkpoint：多轮记忆到底存在哪

### 没有 Checkpoint 时

```python
app = workflow.compile()
app.invoke({"query": "损失函数是什么"})   # 状态用完即丢
app.invoke({"query": "那优化器呢"})       # 全新状态，不知道上一句在说什么
```

图是**无状态的函数**：进什么 state，出什么 state，中间过程不保留。

### 有 Checkpoint 时

```python
_memory_saver = InMemorySaver()                    # 全局单例
app = workflow.compile(checkpointer=_memory_saver)

config = {"configurable": {"thread_id": "15:test_001"}}
app.invoke(initial_state, config=config)
```

引擎在每个 superstep（节点执行完）后，把**完整的 state 快照**存进 `thread_id` 对应的位置。下次用同一个 `thread_id` 调 `invoke`，会先把快照读出来作为起点，再合并本次传入的 `initial_state`。

`thread_id` 就是**会话主键**。相同 = 同一段对话，不同 = 完全隔离。

### 为什么 thread_id 要用 `paper_id:session_id`

```python
thread_id = f"{self.paper_id}:{session_id}"
```

只写 `session_id` 的问题：如果前端对所有论文都用固定的 `session_id="default"`，那么论文 15 的对话历史会串到论文 16 的对话里——**上下文污染**。

论文维度也应该是天然隔离的（不同论文的问答不该共享上下文），所以把 `paper_id` 拼进主键。

### 踩过的坑一：`InMemorySaver` 必须全局单例

```python
# ❌ 错误：写在 __init__ 或 _build_graph 里
def _build_graph(self):
    memory = InMemorySaver()              # 每次 new PaperAgent() 都是新的空内存
    return workflow.compile(checkpointer=memory)

# ✅ 正确：模块级全局
_memory_saver = InMemorySaver()
```

因为路由里是 `agent = PaperAgent(paper_id)`，**每个请求新建一个实例**。如果 saver 跟着实例走，那么第二轮的实例拿到的是全新的空内存，第一轮的快照根本取不到——现象就是"永远记不住"。

`InMemorySaver` 本质是一个进程内的字典，它必须活得比 `PaperAgent` 实例久，所以放在模块级。

### 踩过的坑二：路由重复定义导致参数根本没传到

```python
# routers/paper.py 里出现过两个同名函数
@router.get("/{paper_id}/agent-qa")          # ← 旧版，没有 session_id 参数
def paper_agent_qa(...): ...

@router.get("/{paper_id}/agent-qa")          # ← 新版，有 session_id
def paper_agent_qa(..., session_id: str = "default"): ...
```

FastAPI 注册路由是**先注册先匹配**，请求永远命中第一个旧版，`session_id` 参数压根不进函数体，永远返回 `"default"`。

识别方法：返回体里 `session_id` 和 `thread_id` 字段的值。参数透传成功时应该是 `test_001` / `15:test_001`，不是 `default` / `15:default`。

### 一个绕不开的副作用：messages 越积越长

`add_messages` 无脑追加，跑到第 10 轮，prompt 里就有 10 轮的历史。Token 成本线性上涨，且有效信息被稀释。

这就是"上下文工程"要解决的问题，常见手段：
- **滑动窗口**：只保留最近 N 轮
- **摘要压缩**：把旧历史总结成一句话
- **按需检索记忆**：历史不塞进 prompt，需要时再检索

你的项目当前没做这层，属于合理的技术债，面试问到可以直接说"目前是全量拼接，多轮长会话场景需要引入滑动窗口或摘要压缩"。

---

## 8. 评测：为什么要暴露 trace，为什么要隔离 session

### 为什么不能让 `run()` 只返回答案

如果只返回 `final_answer`，你能测的只有"答案对不对"。但 Agent 的质量不只在答案：

- 它有没有检索？没检索却答对了 → 蒙对的，换个题就崩
- 它走了几步？5 步才答出来 → 太贵，实际不可用
- 反思有没有触发？从没触发 → 说明质检形同虚设

所以要在返回值里暴露过程：

```python
"trace": {
    "step_count": result.get("step_count", 0),
    "tool_calls": result.get("tool_calls_log", []),
    "reflect_times": result.get("reflect_times", 0),
    "reflect_pass": result.get("reflect_pass", None)
}
```

而 `tool_calls_log` 需要在 thought 节点里主动追加记录：

```python
calls_log = list(state.get("tool_calls_log", []))
calls_log.append({"tool": tool_name, "input": tool_input})
```

注意这里是"读旧值 → 生成新列表 → 整体返回"，而不是 `append` 原地修改。原因：list 字段如果没有装 reducer，原地修改不会触发状态更新；用整体替换更安全，也不容易踩到引用共享的坑。

### 三个指标的物理意义

| 指标 | 怎么算 | 说明什么 |
|---|---|---|
| 任务完成率 | 答案非空且不含兜底文案 | 会不会"交白卷" |
| 平均执行步数 | `step_count` 均值 | 成本与效率，逼近上限说明常卡住 |
| **检索工具调用率** | 至少调一次工具的题目占比 | **幻觉风险**：论文内容题不检索就答，等于在赌 |

第三条最有价值。模型的训练数据里有 SASRec、有 Caser，它完全可以不查论文直接凭记忆答——答对了是运气，答错了就是幻觉。这个指标能把这种"看起来正常"的行为揪出来。

### 踩过的坑：评测数据被 Session 污染

第一版脚本，两个实验组用同一套 session_id：

```python
for i, item in enumerate(eval_set):
    session_id = f"eval_{i}"        # ❌ 两组共用
```

结果对照组数据全假：

```
检索工具调用率  0.04   ← 96% 的题不检索
平均执行步数    1.08   ← 几乎全是 1 步
任务完成率      1.00   ← 全对
```

三个信号凑一起就能判断是复用：**不检索 + 单步 + 全对**，只可能是它读了第一组留在 Checkpoint 里的答案。

修复：给每组加前缀隔离。

```python
session_id = f"{run_tag}_{i}"      # withreflect_1 / noreflect_1
```

**教训：凡是带持久化状态的实验，每个实验组必须有独立的会话命名空间。** 这是做 A/B 评测最容易踩、也最难自查的坑——因为数据看起来"很漂亮"。

### 另一个坑：关闭反思时反思节点仍在执行

修之前，`enable_reflection=False` 只是把 `max_reflect` 设成 0，流程仍是 `generate → reflection → END`，反思节点照样调一次 LLM，然后因为 `1 >= 0` 立刻判通过。等于开关关了，钱还在烧。

修法是让它**根本进不去**：

```python
workflow.add_conditional_edges(
    "generate",
    self._route_after_generate,      # max_reflect <= 0 → 直接 END
    {"reflect": "reflection", "end": END}
)
```

**教训："关闭某功能"要关闭它的执行，而不是让它执行完立刻返回。** 两者的成本差一次 LLM 调用。

---

## 9. 三个 bug 的一句话复盘

| bug | 现象 | 根因 | 怎么发现 |
|---|---|---|---|
| `max_reflect=1` | 不合格答案照样输出 | 配额语义与计数时机错位 | 通过率(0.72) < 完成率(1.0) 的矛盾 |
| saver 非单例 | 永远记不住 | 每个请求新建空内存 | 记忆不生效 + 参数正常 |
| 路由重复定义 | session_id 恒为 default | FastAPI 先注册先匹配 | 返回体字段值 |

三个都属于"程序不报错但行为错"的类型。**发现它们的共同方法是：在返回值里埋可观测字段，用数据交叉验证，不要只看"接没接口返回 200"。**

---

## 10. 自测题

能不看笔记答出下面 6 题，这章就算过了：

1. `Annotated[list, add_messages]` 里的 `add_messages` 如果不写，会发生什么？
2. 节点返回的 dict 为什么不包含所有字段？引擎怎么知道其他字段保持原样？
3. `add_edge("tool", "thought")` 和 `add_conditional_edges(...)` 的本质区别是什么？为什么图里有环也不会崩？
4. `max_reflect_times = 1` 为什么会导致重写分支永远不执行？改成 2 的推演过程是什么？
5. `InMemorySaver` 为什么必须定义在模块级而不能放在 `__init__` 里？
6. 如果对照组评测出现"不检索 + 单步 + 全对"，你会先怀疑什么？

---

## 附：和面试问题的对应

| 面试问法 | 答什么 |
|---|---|
| LangGraph 的核心设计思想？ | 状态机 + 有向图。State 共享黑板，Node 单一职责，Edge 控流转，Checkpoint 存快照 |
| 为什么从手写循环换框架？ | 手写版流程耦合在主循环里，加分支要改循环、无法持久化、无法追踪；框架把流程变成数据 |
| Agent 的记忆怎么实现？ | Checkpoint 按 thread_id 存 state 快照，`add_messages` reducer 累积历史；生产环境换 SQLite/Redis |
| 怎么评估 Agent？ | 完成率 / 步数 / 工具调用率 + 开关注思对照实验；关键是暴露 trace 而不是只看答案 |
| Agent 有哪些坑？ | 状态残留、saver 非单例、条件边判断顺序、环缺出口、评测 session 污染 |