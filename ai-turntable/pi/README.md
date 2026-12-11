# 树莓派：从一张空卡做到通电自启

2026-12-02 实测过一遍：Raspberry Pi 4B Rev 1.5（4 GB），Raspberry Pi OS 64 位（Debian 13），10.1 寸屏 1280×800。麦克风板 XVF3800 当时没到货，凡是和它有关的都标了「没测」。

## 这个文件夹里有什么

| 文件 | 在哪运行 | 做什么 |
| --- | --- | --- |
| `deploy.ps1` | 电脑 | 把 `player` 和 `pi` 传到树莓派的 `~/turntable/` |
| `setup.sh` | 树莓派 | 装系统声音库、uv、Python 依赖，装上并启动自启服务。可以重复运行 |
| `turntable.service` | 树莓派 | 自启服务。开机后启动 `run.py`，它再看护各个程序 |
| `asoundrc` | 树莓派 | 麦克风共享设备，由 `setup.sh` 装到 `~/.asoundrc` |
| `wifi-watch.sh`、`wifi-watch.service` | 树莓派 | 只在开发时用。Wi-Fi 掉线又不自己连回时，记录现场并自救。由 `setup.sh` 装上 |
| `hotspot-keepalive.ps1` | 电脑 | 热点被 Windows 关掉时重新打开。只在用热点开发时需要 |

两个 `.ps1` 只能写英文：Windows PowerShell 读不对没有 BOM 的中文，会把注释后面的代码吞掉。

## 一、写卡（你自己在 Raspberry Pi Imager 里点）

卡套的写保护滑块要在解锁位。内置读卡器认不出来时，把滑块拨到正中间再插。

| 项 | 选什么 |
| --- | --- |
| 设备 | Raspberry Pi 4 |
| 系统 | Raspberry Pi OS (64-bit)，带桌面的那个 |
| 存储 | SDHC Card，约 15.7 GB。出现电脑硬盘的名字就停 |
| 主机名 | `turntable` |
| 时区、键盘 | 所在地时区；`us` |
| 用户名 | `pi`，密码自己设 |
| Wi-Fi | 电脑热点的名称和密码，国家选所在国 |
| SSH | 打开，使用公钥认证，公钥是电脑上的 `~/.ssh/id_ed25519.pub` |
| 树莓派 Connect | 关 |

## 二、电脑

- 移动热点：名称 `turntable-dev`（纯英文，不带空格），频段 2.4 GHz，节能关。
- 接通电源时从不睡眠。
- 学校的 Wi-Fi 每隔十几分钟重连一次，热点会跟着关。在 `04_script` 里开一个窗口一直跑着：

```powershell
powershell -ExecutionPolicy Bypass -File .\pi\hotspot-keepalive.ps1
```

用网线直连可以不要热点和这个脚本。没测。

## 三、接线和上电

1. microSD 卡先插进树莓派，扣上去之后够不着。
2. 树莓派扣在屏幕背面的四根铜柱上：芯片面朝外，排针在「Portable Screen」字样那一边，USB 口朝屏幕的接口那一边。拧上 4 颗 M2.5 螺丝，供电的三根小金针靠它压紧。
3. HDMI 转接板（HDMI-H-4B/5B）：小头插树莓派的 HDMI0，大头同时插它下面屏幕板子上的 SMP-HDMI-IN。
4. 27 W 的 PD 电源（5.1 V 5 A）插屏幕的 PD-POWER-IN。树莓派自己的电源口不用插。
5. 第一次开机会自己重启一两次，等 3 分钟。

## 四、让 sudo 不问密码（只做一次，密码你自己输）

```powershell
ssh -t pi@turntable.local "echo 'pi ALL=(ALL) NOPASSWD: ALL' | sudo tee /etc/sudoers.d/010_pi-nopasswd"
```

之后 `pi` 用 `sudo` 不再问密码。这台机器只接受上面那把密钥登录。

`turntable.local` 连不上时换成它的地址。热点下一直是 `192.168.137.111`；不确定就在电脑上跑 `arp -a`，找 `192.168.137.` 开头的那一行。

## 五、搬代码、安装、启动

在 `04_script` 里：

```powershell
.\pi\deploy.ps1
```

```powershell
ssh pi@turntable.local "turntable/pi/setup.sh"
```

`setup.sh` 需要树莓派此刻能上网（通过热点），只有这一步需要。装完后屏幕变黑就是成功：程序起来了，开机时唱针是抬起的。

## 六、平时怎么用

改了代码之后：

```powershell
.\pi\deploy.ps1 -Restart
```

调试页只在树莓派本机开着。从电脑上看，先开一条通道，再用浏览器打开 <http://127.0.0.1:8270>：

```powershell
ssh -N -L 8270:127.0.0.1:8270 pi@turntable.local
```

日志和状态：

```powershell
ssh pi@turntable.local "systemctl --user status turntable --no-pager | head -12; journalctl --user -u turntable -n 30 --no-pager"
```

欠压和温度（`throttled=0x0` 是好的）：

```powershell
ssh pi@turntable.local "vcgencmd get_throttled; vcgencmd measure_temp"
```

## 七、树莓派上和笔记本不同的设置

都在 `player/config.toml` 末尾的 `[pi.*]`，只在 Linux 上生效：

| 设置 | 值 | 为什么 |
| --- | --- | --- |
| `[pi.screen] fullscreen` | `true` | |
| `[pi.screen] render_scale` | `0.5` | 全尺寸只有约 10 帧每秒。按一半尺寸算，由显示放大 |
| `[pi.light] field_res` | `64` | 同上。2026-12-07 实测新画面：每帧 12.6 毫秒，运行中 30 帧每秒；设成 128 是 42 毫秒 |
| `[pi.run] restart_clean` | `true` | 没有键盘：任何程序退出都拉起 |
| `[pi.audio] device` | `""` | 没测。XVF3800 到货后填它的名字 |
| `[pi.mic] device`、`[pi.voice] device` | `"mic_shared"` | 两个程序同时读麦克风板，走 `~/.asoundrc` 里的共享设备。2026-12-07 测过 |
| `[pi.voice] model` | `""` | 语音模型在 Pi 4B 上算 8 秒的话要 18 秒，还会让音乐断音。只跑 openSMILE（8 秒的话 1.3 秒） |

## 八、setup.sh 之外，系统上还动过什么

没有别的。`setup.sh` 做的系统级改动一共六处：装 `libportaudio2`；写 `~/.asoundrc`（麦克风共享设备 `mic_shared`）；用 `raspi-config` 写明开机自动登录到桌面、屏幕不息屏（镜像默认就是这样）；写 `/etc/NetworkManager/conf.d/turntable-wifi.conf`（关 Wi-Fi 省电、掉线后一直重试）；写 `/etc/systemd/journald.conf.d/50-turntable.conf`（日志存到卡上，最多 50 MB）；装系统服务 `wifi-watch.service`。

## 九、已知的

- 没有风扇时，满负荷计算（比如在树莓派上跑离线验收）会到 84 °C 并降频。正常运行约 60 到 66 °C，不降频。散件平放在桌上量的，装进机身后会更热，没测。
- 手边的风扇 Armor Lite V5 看上去是给树莓派 5 的，没有装。
- 树莓派偶尔会自己从热点上掉下来不再连回（2026-12-02 两次），原因没查到。`wifi-watch.sh` 会记录并尝试救回，记录看 `journalctl -t wifi-watch`。
- 成品不联网。那时热点、`hotspot-keepalive.ps1`、`wifi-watch`、Wi-Fi 那个配置文件都用不上。
