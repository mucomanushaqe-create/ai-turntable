#!/bin/sh
# 只在开发时用：树莓派从电脑热点上掉下来又不自己连回去时，先把现场记进系统日志，再一步步自救。
# 哪一步救回来的，就说明问题出在哪一层。没有配置 Wi-Fi 的成品上它什么也不做。
# 看记录： journalctl -t wifi-watch
# 用法： wifi-watch.sh [每隔几秒查一次]
set -u
every="${1:-10}"
say() { logger -t wifi-watch "$*"; }

snapshot() {
    say "link: $(iw dev wlan0 link | tr '\n\t' ' ')"
    say "nm: $(nmcli -t -f DEVICE,STATE,CONNECTION device | tr '\n' ' ')"
    say "soc: $(vcgencmd measure_temp) $(vcgencmd get_throttled)"
    dmesg | grep -iE "brcmf|mmc1" | tail -5 | while read -r line; do say "kernel: $line"; done
}

reachable() {
    # 电脑的热点不回应 ping，所以看的是它的网卡地址还能不能问到：先忘掉，发一个包，再看有没有问回来。
    ip neigh flush to "$1" dev wlan0 2>/dev/null
    ping -c1 -W1 "$1" >/dev/null 2>&1
    ip neigh show to "$1" dev wlan0 | grep -q lladdr
}

down=0      # 连续多少秒够不着网关
step=0      # 已经试到第几步
while sleep "$every"; do
    ssid=$(nmcli -t -f 802-11-wireless.ssid connection show "$(nmcli -t -f NAME,TYPE connection show | grep 802-11-wireless | head -1 | cut -d: -f1)" 2>/dev/null | cut -d: -f2)
    [ -n "$ssid" ] || continue                       # 没配置 Wi-Fi
    gateway=$(ip route show default dev wlan0 2>/dev/null | awk '{print $3; exit}')
    if [ -n "$gateway" ] && reachable "$gateway"; then
        [ "$down" -ge 30 ] && say "back after ${down}s, last step tried: $step"
        down=0; step=0
        continue
    fi
    down=$((down + every))
    [ "$down" -lt 30 ] && continue
    if ! nmcli -t -f SSID device wifi list --rescan yes 2>/dev/null | grep -qx "$ssid"; then
        [ "$step" -ne -1 ] && say "down ${down}s, hotspot \"$ssid\" is not on the air: waiting for it"
        step=-1                                      # 热点自己关了，不是树莓派的问题
        continue
    fi
    [ "$step" -eq -1 ] && step=0
    if [ "$step" -eq 0 ]; then
        say "down ${down}s with the hotspot on the air"; snapshot
        say "step 1: reconnect"; nmcli device connect wlan0 >/dev/null 2>&1; step=1; marked=$down
    elif [ "$step" -eq 1 ] && [ $((down - marked)) -ge 60 ]; then
        snapshot
        say "step 2: reload the Wi-Fi driver"
        modprobe -r brcmfmac_cyw brcmfmac_wcc brcmfmac 2>/dev/null; sleep 2; modprobe brcmfmac; step=2; marked=$down
    elif [ "$step" -eq 2 ] && [ $((down - marked)) -ge 120 ]; then
        say "still down after the driver reload"; snapshot; step=1; marked=$down     # 再从重连试起
    fi
done
