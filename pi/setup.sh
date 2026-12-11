#!/bin/sh
# 在树莓派上运行。把一张刚写好的卡变成能通电自启的唱片机。可以重复运行。
# 前提：代码已经由 deploy.ps1 放到 ~/turntable/player；树莓派此刻能上网（只有这一步需要）。
set -eu

cd "$(dirname "$0")"

# 1. 系统包：sounddevice 需要 PortAudio。
sudo apt-get update
sudo apt-get install -y libportaudio2

# 1a. 不需要键盘和登录：开机自动登录到桌面，屏幕不息屏。镜像默认就是这样，这里写明，不靠默认值。
sudo raspi-config nonint do_boot_behaviour B4
sudo raspi-config nonint do_blanking 1

# 1b. Wi-Fi（只在开发时用）：关掉省电，掉线后一直重试；再装一个掉线时记录现场并自救的看护（wifi-watch.sh）。
sudo tee /etc/NetworkManager/conf.d/turntable-wifi.conf >/dev/null <<'CONF'
[main]
autoconnect-retries-default=0

[connection]
wifi.powersave=2
CONF
sudo nmcli general reload conf
sudo /usr/sbin/iw dev wlan0 set power_save off 2>/dev/null || true

sudo cp wifi-watch.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable wifi-watch.service
sudo systemctl restart wifi-watch.service

# 1c. 日志留在卡上，断电不丢，最多占 50 MB。镜像默认只存在内存里，掉线、死机之后查不到原因。
sudo mkdir -p /etc/systemd/journald.conf.d
sudo tee /etc/systemd/journald.conf.d/50-turntable.conf >/dev/null <<'CONF'
[Journal]
Storage=persistent
SystemMaxUse=50M
CONF
sudo systemctl restart systemd-journald

# 1d. 麦克风共享：sense 和 voice 同时读麦克风板（见 asoundrc 里的说明）。
cp asoundrc "$HOME/.asoundrc"

# 2. uv 和 Python 依赖，版本以 uv.lock 为准。
command -v "$HOME/.local/bin/uv" >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
(cd ../player && "$HOME/.local/bin/uv" sync --frozen)

# 3. 通电自启。
mkdir -p "$HOME/.config/systemd/user" "$HOME/turntable/logs"
cp turntable.service "$HOME/.config/systemd/user/"
systemctl --user daemon-reload
systemctl --user enable turntable.service
systemctl --user restart turntable.service

systemctl --user --no-pager status turntable.service | head -5
