#!/bin/sh
# Read-only register dump of the ESN accelerator (s_axi_control at 0xA0000000) and the PS-PL port width
# registers. No writes: never starts the accelerator and causes no DDR traffic.
# usage: sudo sh regread.sh        (after: sudo xmutil loadapp refit-esn)
set -e
[ "$(cat /sys/class/fpga_manager/fpga0/state)" = operating ] || { echo "fpga0 not operating"; exit 1; }
echo "AFI_FS  (HPM0/1 width) 0xFD615000 = $(busybox devmem 0xFD615000 32)   (expect 0x00000800)"
echo "AFIFM2 RDCTRL (HP0)    0xFD380000 = $(busybox devmem 0xFD380000 32)"
echo "AFIFM2 WRCTRL (HP0)    0xFD380014 = $(busybox devmem 0xFD380014 32)"
for off in 00 04 08 0C 10 14 1C 20 28 2C; do
  echo "ESN +0x$off = $(busybox devmem 0xA00000$off 32)"
done
echo "(ESN +0x00 = 0x00000004 means idle)"
