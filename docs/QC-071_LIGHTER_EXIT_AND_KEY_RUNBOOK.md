# QC-071 Lighter 冷端退出、密钥轮换与德国留档手册

适用 Akira、Neon 和经授权的运维。阶段三仅做离线实现与获批的零下单预检。阶段四点火另需董事会决议，现场填写清单及证据路径后双人签核。以下地址、链 ID 和退出参数在每次演练前核验并记录原始证据。 [QC-070 迁移蓝图](QC-070_LIGHTER_MIGRATION_BLUEPRINT.md) · [影子准入闸门](QC-070_LIGHTER_SHADOW_PREREGISTRATION.md)

## 1. 冷钱包与交易子密钥

- [ ] 为本路准备独立小额账户和冷钱包。主私钥、助记词及备份留在冷端，登记恢复负责人和见证人。核对钱包所有人地址、账户及子账户索引、主/测试网与批准限额。VPS 只由隔离交易服务接收受限交易子密钥。日报和税务流程使用离线归档或单账户只读凭证。
- [ ] 从当时官方市场目录核对 BTC、ETH、SOL、BNB、XRP、DOGE、ADA、AVAX、LINK、SUI、LTC、TRX 的加密永续 market ID、活跃状态、计价和步长，保存带时间的 12 项映射。禁止用宽池、空名单或相似 ticker 替代。 [Lighter 官方 API 密钥规则](https://docs.lighter.xyz/developers/integration-guides/api-keys)
- [ ] 在设置市场白名单前，或由 L1 钱包在 [官方只读令牌页面](https://app.lighter.xyz/read-only-tokens) 生成单账户 `single` 短效 `ro:` token。签名密钥和只读 token 分存，给独立核对进程配置同一获批固定出口 IP。白名单签名 key 的 auth token 可读但不能再创建 `ro:`（71003），该 auth token 受交易所 IP 白名单约束。先前生成的独立 `ro:` 由运维网络 ACL 固定出口。
- [ ] 选已批准的 `api_key_index`（4–254）、指定账户和 SDK 版本。用冷端按官方流程批准公钥注册及非空市场白名单、获批固定公网出口 IP、明确的 UTC 到期时间。预检前用独立认证的只读查询比对账户、公钥、key 类型、市场限制、IP 和有效期。普通 API key 可向开户 L1 钱包发起 secure withdrawal，故索引和冷钱包隔离本身不构成禁止提现证明。保护运行清单，任何限制缺失、空白、错误或到期即冻结新增风险。 [服务端权限与白名单](https://docs.lighter.xyz/developers/integration-guides/api-keys#api-key-restrictions)
- [ ] 提前做两步轮换演练，并登记到期前 14 天及 3 天提醒。第一步为准备和核验，冻结增仓，在单写锁下对账实仓、全部未决意图及旧 key 挂单。优先用另一批准槽位。冷端依次执行 `ChangePubKey` → 用 L1 钱包 `personal_sign` 调 `setApiKeyRestrictions` 一次设齐市场、IP 和有效期 → 独立认证只读核验公钥与全部限制。新公钥初始无限制并且单次配置整体替换。三步验证全部通过后才上传新私钥，按阶段三已获批流程检查 nonce 初值及零下单预检。
- [ ] 第二步为交割，保留单写锁与旧账本。按市场撤除旧挂单、复核晚到和部分成交，最终档案记录旧/新 key 公钥标识和挂单归零证明，再切换凭证、撤销旧 key 并验证状态。到期或撤销不能替代撤单确认。若有无法解释的订单或仓位，停止切换，保留 pending、告警并按第 3 节执行。 [官方有效期及轮换](https://docs.lighter.xyz/developers/integration-guides/api-keys#key-rotation)

## 2. Ethereum L1 退出预演

- [ ] 核对 L1 网络及 chain ID，另核对 Lighter 签名环境的 chain ID。以当期官方部署表和区块浏览器互证网关、状态承诺/证明及退出合约地址、字节码、代理实现、升级/暂停权限与最近升级记录。记录核验区块和来源。
- [ ] 核对该链 USDC 合约、原生或桥接版本、代币精度、入账网络、冷端收款地址、所需 gas、链确认和到账对账方式。普通冷端退出预演需对齐平台订单、仓位、可提余额、链交易及最终到账证据。
- [ ] 把常规退出、L1 强制退出请求和协议 Escape Hatch 分开演练。按当时已发布合约与官档确认触发主体、优先交易队列、未纳入承诺的截止条件、协议状态冻结或证明要求、状态重建的数据来源、证明工具与版本、执行所需时间和最终性。对临界条件和工具缺失设中止分支。当前待核实数值写“待阶段三/四核实”。 [Lighter 协议白皮书](https://assets.lighter.xyz/whitepaper.pdf)
- [ ] 在测试网或可复演的离线状态快照上验证。记录终局余额、交易索引或离线证明标识、预估/实测耗时、手续费及异常处理。**禁止在生产环境触发破坏性退出或冻结协议的操作。** 无法独立验证强制退出预案时，保持资金切换闸门关闭。

| 演练字段 | 现场填写 |
| --- | --- |
| UTC／操作者／见证人／授权编号 | [待填写] |
| 测试网或离线快照／证据路径与 SHA-256 | [待填写] |
| L1 与签名环境 chain ID／区块与合约实现及管理员 | [待填写] |
| USDC 地址／精度／冷端接收地址核验 | [待填写] |
| 优先请求、超时触发条件／证明工具与版本 | [待填写] |
| 预估与实测耗时／费用／最终性／对账结果 | [待填写] |
| 缺项、负责人、签核结论 | [待填写] |

## 3. 熔断、应急减仓与反切

1. Lighter 停服、盘口深度枯竭、费率或资金费偏离预登记、权限漂移或核对失败时，冻结新增仓位和新挂单，保留订单日志与市场证据。沿用 25% 软熔断及 40% 硬熔断，硬停机持久化。登记事件 UTC、触发证据、决议和负责人。
2. 从独立只读渠道核实实仓、可用保证金、活动/未决订单、nonce 与迟到成交。仅逐个已授权市场撤销已确认挂单并核对最终成交。白名单 key 不支持跨市场 `cancel-all` 或 dead man’s switch。若实仓可信且市场仍可执行，仅对实际持仓发送受价格和数量保护的 `reduce_only` 单，按确认后的余量继续。未知状态保留 pending，转获批人工处置，严禁盲目重发或强行反向开仓。
3. 自动撤单或减仓无法完成时，由 Akira 通过官方前端 0–3 界面 key 逐市场撤单并手动只减仓平仓。记录订单、成交和每项残余，保持机器人停机。界面操作不消耗机器人 key nonce。重启先走独立认证只读对账，任何未知仓位、挂单或无法解释的成交都 fail-closed，禁止自动写入或自动复位水位。对账闭环且获重新授权后再恢复。
4. 需要人工冷端退出时执行第 2 节的已核实预案。反切前暂停 Lighter 自动写入，在同一切换记录中确认两边仓位、挂单、水位和现金。相关资金或订单仍在途时继续保持冻结。经审批后仅启用指定场所，留存单写锁及四眼证据，**严禁 BingX 与 Lighter 双主下单**。所有未平残余、现金和费用均逐项记入交割对账。

## 4. 德国合规和年度交付

- [ ] 点火前保存最新 ToS 版本日期、访问日期、适用产品和受限辖区原文。核对本人实际居住地、操作所在地、实体注册/主要营业地及受限主体条件。归档账户/产品资格的核验结论和证据，由适当资格人员确认。QC-070 所见版本仅供留档。 [Lighter ToS](https://lighter.xyz/terms)
- [ ] 从独立归档准备本地输入。SQLite 合同为 `lighter_tax_events(raw_json TEXT NOT NULL)`，每行存一份原始 UTF-8 事件 JSON；数据源也可为每行一份同结构 JSON 的 JSONL，可同时提供两者。SQLite 输入须为稳定归档，保留配对的 `-wal`；工具复制并校验 DB/WAL，按 `mode=ro` 打开副本。禁止直接使用现役库。此交付只定义离线归档接口，事件写入由后续适配器另行实现与核验。
- [ ] 原始事件按 `utc_timestamp`（RFC3339，含 offset）、`event_type`、`asset`、`venue_event_id` 组织，另附市场、方向、金额、链、交易哈希和对账状态。金额优先保存十进制字符串，`asset` 为折算金额的结算币；永续成交的 `quantity_raw` 可是基础数量。EUR 对价按 UTC 日，FX CSV 列为 `date,asset,eur_rate,source`，一日一币一行，汇率单位为每 1 个结算币对应的 EUR。来源由归档人员核实。工具不下载汇率。缺汇率记 `MISSING_FX`；有汇率但缺折算基数记 `MISSING_AMOUNT`。
- [ ] 分别按现金流类别核对原始凭证。成交的 `eur_value` 折算其名义额，佣金和资金费使用各自原始金额，清算/ADL 用已实现 PnL，划转用转账数量。保留各金额字段的原始符号，成交名义额不用于汇总应税利润，也不可把成交携带的费用字段与独立费用事件重复计入。相同类型与事件 ID 去重，冲突原始凭证需先对账。Excel 中将金额和 ID 列按文本导入，以保留高精度，UTF-8 BOM 负责文字编码。
- [ ] 每 UTC 年度在新归档目录导出一次，检查两张 CSV 和最后发布的 `manifest.json`。重新计算 SHA-256，核对源 DB+WAL/JSONL、FX、输出行数、缺值及未对账数。任何修订另建版本目录并保留上版与理由，归档介质设为只读并备份。输出目录所在文件系统需支持硬链接，以独占发布完整归档文件。

```powershell
.\.venv\Scripts\python.exe -B -m quantcore.ops.lighter_tax_export --year 2026 --raw-events D:\TaxArchive\lighter\raw-events.jsonl --fx-csv D:\TaxArchive\fx\eur-daily.csv --out-dir D:\TaxArchive\lighter\2026-v1
```

用 SQLite 归档时将 `--raw-events` 换为 `--db <档案库路径>`，或者同时提供两个来源。

| 交给 Steuerberater 的材料 | 交付前核对 |
| --- | --- |
| 年度档案的 `lighter_tax_pnl_events_<year>.csv`、`lighter_tax_transfers_<year>.csv` 和 `manifest.json` | CSV SHA-256、口径说明、UTC 年界、版本及完整性。 |
| 平台原始成交、佣金、小时资金费、清算/ADL 和账户快照 | 不可改原始凭据、每笔 ID、币种与数量、未对账项目说明。 |
| USDC 充值、提现、内部划转和链上凭证 | 归档链 ID、交易哈希、到账时间、Hash 对账以及年初年末余额。 |
| EUR 每日汇率表、来源凭据、差异与补证计划 | FX 缺失及异常一览、原始来源时间；保留所有补版。 |

本工具提供原始凭据底稿。BMF 2025-03-06 指引为留档参考，交易和产品税务定性、汇率适用性及申报由德国持牌税务师核定。 [BMF 源文件入口](https://www.bundesfinanzministerium.de/Content/DE/Downloads/BMF_Schreiben/Steuerarten/Einkommensteuer/2025-03-06-einzelfragen-kryptowerte.html)
