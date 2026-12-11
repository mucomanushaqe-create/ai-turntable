# 消息与接口

2026-12-02 第一版。五个程序之间只通过这里写的消息说话。改字段先改这份文档。

## 1. 怎么传

- 本机 UDP，一条消息是一个 UTF-8 的 JSON 对象，必有 `type`，发送方加 `t`（`time.time()`）。
- 每个程序绑定自己的一个口（`config.toml` 的 `[net]`），只从这个口收。
- 发了就不管：对方不在，发送方不报错、不等待、不重试。
- 收到看不懂的消息，丢掉，不报错。发给不认识的程序名，同样丢掉。
- 统一用 `common.Bus`，不要自己开 socket。

## 2. 谁发给谁

```
调试页 ──sim──▶ sense ──input──▶ state ──state──▶ music ──layers──▶ light
   │                               ▲        ├────▶ light
   └────────────set────────────────┘        ├────▶ arm
                                            └────▶ 调试页
每个程序 ──alive──▶ 调试页（每秒一次）      music ──layers──▶ 调试页
```

`voice`（2026-12-05 加）是第六个程序，和 sense 并列：`voice ──input──▶ state`，`voice ──alive──▶ 调试页`。

感知只写状态，音乐和光只读状态。光不听麦克风，只听音乐发来的 `layers`。

## 3. 消息

### `sim`　调试页 → sense

模拟一次硬件输入。sense 收到后当成真的硬件事件处理。字段和 `input` 相同。调试页的「情境演示」按钮发的是 `set` 的 `pin`，不走这条。

### `input`　sense → state

一条消息只带发生了的那几项。

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `play` | `1` | 播放键按了一下。state 把 `awake` 翻转 |
| `knob` | 整数 | 旋钮转了几格，正数是调大 |
| `mic` | 0…1 | 房间的活跃程度（响度高出底噪多少）。等同于写 `room` |

| `radar` | 对象 | 雷达此刻看到的，见下。每秒 `[radar] send_hz` 次 |

`radar` 的内容：

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `present` | 0 或 1 | 有没有人。任何一块在线的雷达看到人就是 1 |
| `people` | `[[x, y], …]` | 每个人的位置，米，机身坐标（原点在机身中心，x 向右，y 向后，和硬件说明一致）。只有 LD2450 给位置；几块雷达看到的同一个人（相距不到 `merge_m`）并成一个。没有就是 `[]` |
| `online` | 名字的列表 | 这一刻在线的雷达，名字是 `[[radar.units]]` 里的 `name` |

一块雷达都不在线时，sense 不发 `radar`。state 超过 `[radar] timeout_seconds` 没收到，就当没有雷达：`presence` 回到调试页或 `presence_start` 给的值，`people` 为 `[]`。雷达坏了、拔了，音乐和光照常。

LD2410C 报「无人」时，帧里的距离字段留着上一次的旧值（2026-12-04 实测），所以只用它的 `state`，不用距离。

麦克风在线时，sense 每秒 `[mic] send_hz` 次发 `mic`：只是响度高出底噪多少，不存也不发任何音频。麦克风掉线时，sense 发一次 `room_start`（`[state]`），然后不再发 `mic`，房间值不会停在最后听到的那一刻。没接麦克风（`[mic] enabled = false`）时 sense 不发 `mic`；调试页的 `sim` 照常可用。真麦克风在线的时候，它在 1/`send_hz` 秒内就会盖掉调试页的 `sim` 的 `mic` 和 `set` 的 `room`。

`voice` 字段由 voice 程序发，不经过 sense。一段话说完、算完之后发一条：

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `arousal` | 0…1 | 这段话听起来有多活跃，相对这个人自己的基线：0.5 是他平时的样子 |
| `valence` | 0…1 | 这段话偏明亮还是偏低沉，相对基线：0.5 是平时，1 更明亮 |
| `conf` | 0…1 | 对这一条的把握：话越长、越高出底噪、基线攒得越多，越大。基线一点没攒时只有满分的 `[voice] cold_conf` 倍，攒够后到满分 |
| `seconds` | 数 | 这段话有多长 |
| `acoustic` | 对象，可选 | 第二个、独立的活跃度读数，用 openSMILE 的声学特征算，只给调试页和人对照模型的读数用。**目前没有任何程序读它**：state 只把它原样带给调试页，不用它算 `tone` 和 `energy`，音乐和光也不看。见下 |

**没有模型时**（`[voice] model = ""`，树莓派上就是这样，2026-12-07 实测模型在板子上跑不动）：`arousal`、`valence`、`conf` 三个字段**不出现**，消息只有 `seconds` 和 `acoustic`；这一段没听出人声（`acoustic` 也没有）就什么都不发。state 收到这样的 `voice` 照样记下来、放进 `state` 消息的 `voice`（所以调试页能显示 `acoustic`，`voice` 里也就没有 `arousal`、`valence`、`conf`），但它对 `energy` 和 `tone` 没有任何影响，等于 `conf` 为 0。三个字段只出现一部分、或值不对的，整条丢掉，和以前一样。

`acoustic` 的内容（`[voice.acoustic]`，全部数值是猜的，没用真人说话测过）：

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `arousal` | 0…1 | 这段话按声学特征算出来的活跃度，0.5 是这个人平时的样子，算法和模型的 `arousal` 一样（对自己的基线，`span_sd` 个标准差走到 0 或 1） |
| `trust` | 0…1 | 声学基线攒了多少，规则同模型：按权重算的段数 / `baseline_segments`，到 1 为止。基线年轻时 `arousal` 不可信，调试页上声学标记会变淡 |
| `features` | 对象 | 每个特征一项：名字 → `{"value": 原始值, "z": 偏离自己平均几个标准差}`。名字：`pitch` 音高（平均基频，半音）、`pitch_range` 音高起伏（基频 20 到 80 百分位差几个半音）、`loudness` 响度、`rate` 语速（响度峰每秒几个）、`voiced_share` 有声比例 |

`arousal` = 0.5 + 加权平均的 `z` / (2 * `span_sd`)，加权平均 = sum(权重 * z) / sum(|权重|)，权重在 `config.toml` 的 `[[voice.acoustic.features]]`。基线没数据时 `z` 是 0，读数是 0.5。算平均前每个 `z` 先限制在 ±`span_sd` 以内。

注意：`loudness` 和 `rate` 量的是整个房间，不只是人声。本机自己放的音乐在房间里时，这两项会跟着音乐走；`loudness` 还是整段的平均，停顿也算进去。所以它们的权重只有 0.5。`voiced_share` 和响度不独立：声音很小时有声比例会掉，可能低于 `min_voiced_share`，那一段就没有 `acoustic`。

没有 `acoustic` 的情况（这时消息其余部分照常，调试页上声学一栏显示 –）：`[voice.acoustic] enabled = false`、`opensmile` 装不上、这一段提取出错、这一段有声的部分不到 `min_voiced_share`（当作没听出人声，也不进基线）。前三种会在 `alive` 的 `voice_acoustic` 里说明，没出错时是 `"on"`。

voice 只在内存里处理音频：一段话算成这几个数之后立刻丢掉采样。不存音频，不转写文字，不发音频。模型和声学读数都没有、没有声卡、没人说话时，voice 什么都不发，其余程序照常。

以后加：`needle`（唱针）。

### `set`　调试页 → state

直接写 state 的输入，绕过 sense。只带要改的项。

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `room` | 0…1 | 房间的活跃程度。state 仍会对它做平滑和引导 |
| `presence` | 0…1 | 有没有人。有雷达在线时不起作用，`presence` 跟雷达 |
| `phase` | 0…1 或 `null` | 手动指定一天的进度；`null` 交还给时钟 |
| `tone` | 0…1 或 `null` | 手动指定「听到的明暗」（0 低沉，0.5 平时，1 明亮），盖过声音读数；`null` 交还给声音。state 仍会对它做跟随和引导 |
| `pin` | `{"energy": 0…1, "tone": 0…1}` 或 `null` | 演示用：把发出的 `energy` 和 `tone` 钉在这两个数上；`null` 放开。两个数缺一个、不是数，整个 `pin` 当作 `null`；超出 0…1 的数截到 0…1 |
| `awake` | 0 或 1 | 直接落针或抬针 |
| `volume` | 0…1 | 音量 |
| `sparkle` | 布尔 | 点缀音开关 |
| `acrylic` | 布尔 | 亚克力模拟开关（只在开发时用） |

### `state`　state → music、light、arm、调试页，每秒 10 次

除了每秒 10 次的定时发送，每收到一条 `input` 或 `set` 还会立刻多发一条（手感环要在 0.1 秒内开始）。`seq` 两种都计，所以有输入时每秒多于 10 条，间隔不均匀。

arm 把收到的第一条 `state` 当作唱臂现在的位置，只对之后 `awake` 的变化动作。

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `seq` | 整数 | 每发一条加一 |
| `mode` | `"live"` / `"demo"` | 当前档 |
| `awake` | 0 或 1 | 唱针是否落下（目标值）。arm 读这个 |
| `awake_level` | 0…1 | `awake` 的线性斜坡，几秒走完。到 0 时精确等于 0。音乐和光读这个 |
| `energy` | 0…1 | 房间有多活跃，已经过「先跟随再引导」。声音读数的活跃度会把它往上或往下推一点 |
| `tone` | 0…1 | 色调：0 沉静，1 明亮，已经过「先跟随再引导」。音乐据此选和声和明暗，光据此定整团光的亮度和四团颜色的占比 |
| `presence` | 0…1 | 有没有人，已平滑。有雷达在线时跟雷达；没有时是调试页或 `presence_start` 给的值。音乐和光现在还没有用它 |
| `people` | `[[x, y], …]` | 雷达看到的人的位置，米，机身坐标。没有雷达或没人时是 `[]` |
| `phase` | 0…1 | 一天的进度，0 早晨，1 入睡前，已平滑 |
| `style` | 字符串 | 当前风格的名字，对应 `config.toml` 的 `[styles.<名字>]` |
| `volume` | 0…1 | 音量 |
| `sparkle` | 布尔 | 点缀音是否打开 |
| `acrylic` | 布尔 | 亚克力模拟是否打开 |
| `room` | 0…1 | 未经平滑的输入，只给调试页显示 |
| `pin` | 对象或 `null` | 演示钉住时是 `{"energy": x, "tone": y}`，就是 `energy` 和 `tone` 此刻显示的两个数；没钉是 `null`。调试页靠它点亮当前的演示按钮 |
| `voice` | 对象或 `null` | 最近一条 `input` 的 `voice`，另加 `age`（距收到它过了多少秒）。还没收到过是 `null`。没有模型时它没有 `arousal`、`valence`、`conf`，只有 `seconds`、`acoustic`、`age`。state 用它算 `tone` 和 `energy`；音乐和光不直接读它 |

### `layers`　music → light、调试页，每个音频块一次（约每秒 47 次）

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `levels` | 4 个 0…1 | 每层长音此刻的音量，1 是这层的满音量。含层自己的进出和起伏，不含总音量，不含 `awake_level` |
| `tint` | 0…1 | 和声的位置。和声换了它才变。光现在不读它，只给调试页显示 |
| `spark_seq` | 整数 | 每响一个点缀音加一。光看到它变了就闪一下 |
| `spark_amp` | 0…1 | 最近这个点缀音有多响 |
| `spark_pos` | 0…1 | 最近这个点缀音的音高，0 低 1 高。光可以用来决定闪在哪 |

层和颜色一一对应，顺序固定：

画面是黑底上的一团光，由四团颜色各自的光叠成。每团的大小只由 `energy`（活跃度）和 `tone`（明暗）定：明快 = 活跃 × 明亮，安宁 = 平静 × 明亮，低沉 = 平静 × 低沉，紧绷 = 活跃 × 低沉。音乐的层不改变大小和颜色，只让绑定的那一团呼吸：该层越响，这一团的光越亮（最多亮到音量为 0 时的 1 / (1 - `breath_depth`) 倍），别处不会因此变暗。

| 层 | 音乐 | 光 |
| --- | --- | --- |
| 0 | 根基长音。最先进，最后出 | 低沉（蓝紫 #7F86D2） |
| 1 | 第二层 | 安宁（薄荷 #9FE3D2） |
| 2 | 第三层 | 紧绷（暗红 #C93F63） |
| 3 | 最高最亮的一层，`energy` 高时才有 | 明快（暖橙 #FFA928） |

绑定在 `config.toml` 的 `[styles.*.light] layer_of`。`tint` 光现在不读。

光超过 2 秒没收到 `layers`（音乐没在跑），四层都按 `[light] default_level` 算，不黑屏。

### `alive`　每个程序 → 调试页，每秒一次

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `name` | 字符串 | `sense` / `state` / `music` / `light` / `arm` / `voice` |
| `errors` | 整数 | music 和 light 报：出过多少次被自己接住的异常。正常是 0 |
| 其余 | | 各程序自己的少量读数：sense 的 `radar`（每块雷达的名字 → 是否在线）、`radar_errors`（串口出错的总次数）、`mic`（麦克风是否在线）、`mic_level`（0…1，同 `input` 的 `mic`）、`mic_db`（平滑后的响度，dBFS）、`mic_floor_db`（底噪，dBFS）、`mic_errors`（声卡出错的总次数）、`mic_overflows`（声卡来不及交付、丢过多少次输入）、`mic_error`（最近一次的错误，没事时是 `""`）；light 的 `fps`；voice 的 `voice_mic`（声卡是否在送音频）、`voice_model`（模型是否装好；`[voice] model = ""` 时是 `false`，不算出错）、`voice_segments`（算过多少段）、`voice_skipped`（歇息期间说完、没算就丢掉的段数）、`voice_seconds`（最近一段算了多少秒）、`voice_acoustic`（声学读数：`"on"` 在算，`"off"` 配置里关了，其他是最近一次的错误）、`voice_errors`、`voice_error`（最近一次的错误，没事时是 `""`）；music 的 `blocks`（已出的音频块数）、`audio`（`"device"` 走声卡，`"silent"` 声卡打不开、只算不出声）、`underruns`（来不及出的块数） |

调试页的 `GET /status` 返回 `{state, layers, alive, readings}`：最近一条 `state`、最近一条 `layers`、每个程序距上次 `alive` 的秒数、每个程序上次 `alive` 里的读数。

## 4. state 怎么算

每一步（`dt` 秒）：

```
follow += (room - follow) * (1 - exp(-dt / follow_tau))      # 几秒
slow   += (room - slow)   * (1 - exp(-dt / guide_tau))       # 几分钟；demo 档压成几十秒
goal    = goal_morning + (goal_night - goal_morning) * phase
energy  = clip(follow - lead * (slow - goal), 0, 1)
```

房间一变，`energy` 在几秒内跟上全部变化（先跟随）；之后 `slow` 慢慢追上来，`energy` 被拉向这个 `phase` 该有的水平（再引导）。稳态是 `(1 - lead) * room + lead * goal`。

- `tone`：和 `energy` 同一个算法，输入换成「听到的明暗」`heard`：

  ```
  w       = voice.conf * exp(-voice.age / voice_hold_seconds)      # 一段话的影响随时间淡掉；没有 voice 时 w = 0
  heard   = 0.5 + (voice.valence - 0.5) * w                        # `set tone` 给了数就直接用它
  tfollow += (heard - tfollow) * (1 - exp(-dt / tone_follow_tau))
  tslow   += (heard - tslow)   * (1 - exp(-dt / tone_guide_tau))
  tgoal    = tone_morning + (tone_night - tone_morning) * phase
  tone     = clip(tfollow - tone_lead * (tslow - tgoal), 0, 1)
  ```

  听到低沉的话，`tone` 先跟着沉下去，再被慢慢带回这个钟点该有的色调。没有声音读数时稳态是 `0.5 + tone_lead * (tgoal - 0.5)`。
- 声音读数的活跃度进 `energy`：上面 `energy` 式子里的 `room` 换成 `clip(room + voice_energy * (voice.arousal - 0.5) * we, 0, 1)`，`we = voice.conf * exp(-voice.age / voice_energy_hold_seconds)`：这一项淡得比色调快得多，话说完不会一直顶着或压着 `energy`。`state` 消息里的 `room` 仍是没加这一项的原值。
- `phase`：live 档由系统时钟算（`day_start_hour` 到 `day_end_hour` 映到 0…1，之外为 1）；demo 档是启动后经过的时间除以 `day_seconds`，到 1 后回 0。`set phase` 可以手动盖过。输出前用 `phase_tau` 平滑。
- `presence`：最近 `timeout_seconds` 内收到过 `radar` 时，朝 `radar.present` 走，变大用 `presence_rise_tau`，变小用 `presence_fall_tau`（来得快、走得慢）；否则直接等于调试页或 `presence_start` 给的值，不平滑。只带 `radar` 的 `input` 不触发立刻多发一条 `state`，等下一个定时步。
- `pin`（`set`，演示用）：有有效的 `pin` 时，`state` 消息里的 `energy` 和 `tone` 就是钉的两个数，反应记录里记的也是它们。上面的跟随和引导照常用真实输入在底下算，不受影响；`pin` 放开后，`energy` 和 `tone` 立刻是没钉时本该有的值，不另做过渡（音乐和光自己会平滑）。其余字段（`awake_level`、`phase`、`presence` 等）不受 `pin` 影响。
- `awake_level`：朝 `awake` 线性移动，上行 `wake_seconds` 走完，下行 `sleep_seconds` 走完。
- 反应记录：追加到 `data/reactions.jsonl`，每行 `{"t", "kind", "energy", "tone", "phase", "presence", "volume", "style"}`。`kind` 是 `lift`（抬针，否定）、`volume_down`（否定）、`volume_up`（肯定）、`stay`（落针后 `stay_seconds` 没人动，肯定）。不存音频。

## 5. 引擎接口

音乐和光各分成两个文件：引擎是纯计算，不碰声卡、屏幕、网络、时钟；外壳负责实时的输入输出。离线渲染和自动验收直接调引擎。

```python
# state.py
class StateEngine:
    def __init__(self, cfg: dict): ...
    def set(self, **inputs) -> None          # 同 `set` 消息的字段
    def event(self, **inputs) -> None        # 同 `input` 消息的字段
    def step(self, dt: float, clock: float) -> dict   # clock 是 epoch 秒；返回一条 `state` 消息（不含 type、t）

# voice_engine.py
class Segmenter:
    def __init__(self, cfg: dict): ...                    # cfg 是 [voice] 这张表
    def feed(self, samples: np.ndarray) -> list[tuple[np.ndarray, float]]
        # samples：float32，单声道，[voice] sample_rate。返回这一块里说完的段：(采样, 高出底噪多少 dB)。

class Baseline:
    def __init__(self, cfg: dict, path: Path | None): ... # path 为 None 时不读不写文件
    def update(self, arousal: float, valence: float, weight: float) -> dict
        # 模型的原始值进，返回 {"arousal", "valence", "trust"}：前两个是相对基线的 0…1，trust 是基线攒够了多少（0…1）。

class Reader:
    def __init__(self, cfg: dict, model=None, path: Path | None = None): ...
        # model：callable(samples) -> (arousal, valence) 原始值；None 时按 [voice] model 载入 ONNX，载不了就没有模型。
    def read(self, samples: np.ndarray, snr_db: float) -> dict | None   # 一条 `voice`，或 None

# music_engine.py
class MusicEngine:
    def __init__(self, cfg: dict, seed: int = 0): ...
    def render(self, n: int, state: dict) -> np.ndarray   # float32，形状 (n,)，单声道，取值在 [-1, 1] 内
    def layers(self) -> dict                               # 刚渲染完的这一块对应的 `layers` 消息（不含 type、t）

# light_engine.py
class LightEngine:
    def __init__(self, cfg: dict, size: int, seed: int = 0, bleed: float = 0.0): ...   # size：圆的直径，像素
        # bleed：画面比圆孔多出的半径，按圆孔半径的比例；此时 size 是多画后的圆的直径，圆孔的边缘在 size / 2 / (1 + bleed) 处。0 = 只画圆孔。
    def render(self, dt: float, state: dict, layers: dict | None) -> np.ndarray
        # uint8，形状 (size, size, 3)，RGB。圆内切于这个正方形，圆外全 0。
        # layers 为 None 表示音乐不在，各层按 `[light] default_level` 算。
    def layer_field(self, i: int) -> np.ndarray
        # float，形状 (size, size)，0…1，圆外为 0：上一帧里第 i 层音乐绑定的那一团光的亮度项（已含这一层的呼吸和落针的揭开）。验收用。
        # 只随自己这层的音量变，逐点不降；别的层音量怎么变都不影响它，四层互相独立。
```

- 引擎内部的时间只靠累加 `n / sample_rate` 或 `dt`，不读系统时钟。同样的输入和 `seed` 得到同样的输出。
- `state` 参数就是一条 `state` 消息的字典；可能缺字段，缺了用合理的默认值，不抛异常。
- 所有参数从 `cfg` 读（`common.load_config()` 的返回值），代码里不写死。

## 6. 2026-12-10 增补：更多感知来源、dominance（掌控感）

本节是新增的。凡与上文冲突处以本节为准。所有权重都是起始值，各来源相同，未用真人或真硬件测过。

### `input` 新字段 `body`　sense → state

心跳和呼吸雷达（Seeed MR60BHA2，60 GHz，`vitals.py`，`[vitals]`）每秒发一次：

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `heart_bpm` | 数，可选 | 心率，每分钟次数。30 到 220 之外的值整条丢掉 |
| `breath_bpm` | 数，可选 | 呼吸，每分钟次数。3 到 60 之外的丢掉 |
| `distance_m` | 数，可选 | 雷达报的距离，米。state 目前不用 |

两个都没有就不发。雷达报「没人」时，旧的心率和呼吸作废。`[vitals] enabled = false`（默认）时 sense 不开它，其余照常。

### `voice` 新字段

- 模型的第三个输出 `dominance`（0…1，0.5 是这个人平时的样子），相对它自己的基线（`data/voice_baseline_dominance.json`，旧基线文件不变）。模型只给两个输出时没有这个字段。模型输出的顺序由 `[voice] model_outputs` 定，默认 arousal、dominance、valence（audEERING 模型和 Wav2Small 都是这个顺序）。
- `acoustic` 里新增 `dominance`：同一组声学特征按 `[voice.acoustic.dominance]` 的权重算（默认：音高比平时低、音高起伏比平时小 = 更有掌控感）。这是假设，研究结论不一致。
- 没有模型时，`acoustic` 里新增 `conf`，规则同模型的 `conf`。

### `state` 新字段

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `dominance` | 0…1 | 掌控感，0.5 是平时。各来源按把握加权平均后跟随（`dominance_follow_tau`），不做按钟点的引导：没有研究给出目标值 |
| `body` | 对象或 `null` | 最近一条 `body`，另加 `age` |
| `motion` | 对象或 `null` | 离机身最近的人：`speed`（移动比平时快慢，0…1）、`approach`（朝机身走来 > 0.5，走开 < 0.5）、`trust` |

### state 怎么算（增补）

- `energy` 式子里的 `room` 现在依次加上：模型 arousal 一项（同前）；没有模型时声学 arousal 一项（`acoustic_energy` × (arousal − 0.5) × conf × 衰减）；身体一项（心率、呼吸各自对自己的基线，平均后 × `body_energy` × 把握）；移动一项（`motion_energy` × (speed − 0.5) × 把握）。最后截到 0…1。
- 身体和移动的基线：滑动平均和方差，时间常数 `body_baseline_tau`；`body_span_sd` 个标准差走到 0 或 1；把握从 `cold_trust` 随基线攒够涨到 1。
- `dominance` 的来源：模型 dominance（权重 × conf × 衰减）、声学 dominance（权重 × conf × 衰减）、走近或走开（权重 × 把握）。权重在 `dominance_weights`。
- `pin` 不影响 `dominance`。

### 引擎接口（增补）

`Reader` 的 `model` 现在可以返回 `(arousal, valence)` 或 `(arousal, valence, dominance)`。
