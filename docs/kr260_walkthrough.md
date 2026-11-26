# KR260 board setup

A step-by-step guide to get an AMD Kria KR260 from a blank microSD card to a board that is ready for the
ReFIT accelerator. No FPGA or embedded Linux experience is assumed.

- **Time:** about an hour, most of it waiting for downloads and the system upgrade.
- **End result:** the board runs Ubuntu 24.04.5, you can log in over the network, the FPGA tools work, the
  DMA buffer driver the accelerator needs is loaded, and every check in [step 8](#8-verify-the-board) passes.
- **Next:** to load and test the accelerator, continue with [board/README.md](../board/README.md).

**Where this comes from.** Everything here was done on a KR260 (Ronnie's board) between 2026-11-24 and
2026-11-26. It follows AMD's official guide,
[Kria KR260, Linux boot, Ubuntu 24.04](https://xilinx.github.io/kria-apps-docs/kr260/linux_boot/ubuntu_24_04/build/html/docs/sdcard.html),
and links to the matching official page in each step. When we saw something different from the official
page, both are given. `docs/deployment_guide.md` is an earlier plan written before the board was set up;
where they differ, follow this file.

## Contents

0. [What you need](#0-what-you-need)
1. [Write the SD card](#1-write-the-sd-card-pc)
2. [Connect the board](#2-connect-the-board)
3. [Open the serial console and power on](#3-open-the-serial-console-and-power-on)
4. [First login and network](#4-first-login-and-network)
5. [Log in over SSH](#5-log-in-over-ssh)
6. [Update and install packages](#6-update-and-install-packages)
7. [Build and load the DMA buffer driver](#7-build-and-load-the-dma-buffer-driver)
8. [Verify the board](#8-verify-the-board)
9. [Optional: SSH key login](#9-optional-ssh-key-login)
10. [Optional: boot firmware](#10-optional-boot-firmware)
11. [Troubleshooting](#troubleshooting)

Commands in grey boxes run **on the board** unless the step says **PC**.

## 0. What you need

| Item | Notes |
|---|---|
| KR260 board and its DC power supply | The supply plugs into the DC jack J12 |
| microSD card | A fresh card for each board: the image locks itself to the first Kria board it boots on (see Troubleshooting). The official pages don't give a minimum size; use 32 GB or more to leave room |
| microSD card reader for the PC | |
| USB-A to micro-B cable **that carries data** | For the serial console (J4). Some micro-USB cables only charge; those show no COM port |
| Ethernet cable, and a router with DHCP and internet | The board needs internet for the package installs |
| PC with Raspberry Pi Imager | <https://www.raspberrypi.com/software/> (Windows, macOS, Linux) |
| PC serial terminal | PuTTY or Tera Term on Windows (the official page suggests either) |
| Optional: USB keyboard and mouse, DisplayPort monitor | Not needed; this guide uses the serial console and SSH only |

## 1. Write the SD card (PC)

Official: [Step 1, set up the SD card image](https://xilinx.github.io/kria-apps-docs/kr260/linux_boot/ubuntu_24_04/build/html/docs/sdcard.html).

1. Download the **Kria Ubuntu 24.04 LTS** image from <https://ubuntu.com/download/amd#kria-k26>
   (the latest SD card image). We used Ubuntu Server 24.04.2.
2. Put the microSD card in the PC's card reader and open **Raspberry Pi Imager**.
3. For the operating system, choose **Use custom** and select the downloaded image file. Imager reads
   compressed images directly, so there is no need to unzip it first.
4. For storage, select the microSD card. **Check it's the card**: everything on the selected drive is
   erased.
5. Write. If Imager offers to apply OS customisation settings, decline; this image is set up at first login
   instead.
6. Wait for writing and verification to finish, then eject the card.

## 2. Connect the board

Official: [Step 2, connect everything](https://xilinx.github.io/kria-apps-docs/kr260/linux_boot/ubuntu_24_04/build/html/docs/connections.html).
Connect in this order, and **leave power for last**:

1. Insert the microSD card into the slot **J11**.
2. Plug the micro-B end of the USB cable into **J4**. Don't plug the other end into the PC yet.
3. Plug the Ethernet cable into **J10D**, the **top-right** Ethernet port, and the other end into your
   router. Linux calls this port `eth1`.
4. Plug the power supply into the DC jack **J12**, but don't plug it into the wall yet.

## 3. Open the serial console and power on

Official: [Step 3, UART](https://xilinx.github.io/kria-apps-docs/kr260/linux_boot/ubuntu_24_04/build/html/docs/uart.html).
The serial console lets you watch the board boot and log in before it has a network address.

1. **PC:** plug the USB cable from J4 into the PC.
2. **PC:** find the COM port. On Windows, open **Device Manager**, then **Ports (COM & LPT)**.
   - The official page says four COM ports appear and **the second-numbered one** is the console.
   - On our PC only **one** COM port appeared (COM5) out of the four "USB Serial Converter A" to "D"
     interfaces, and that one was the console.
   - If no COM port appears: try another cable (it may be charge-only), or install the FTDI virtual COM port
     driver from <https://ftdichip.com/drivers/vcp-drivers/>.
   - The port appears even while the board has no power.
3. **PC:** open the port in your terminal program with these settings:

   | Setting | Value |
   |---|---|
   | Speed (baud) | 115200 |
   | Data bits | 8 |
   | Stop bits | 1 |
   | Parity | None |
   | Flow control | None |

   In PuTTY: **Connection type** = Serial, **Serial line** = your COM port (e.g. `COM5`), **Speed** =
   `115200`; the other values are under **Connection > Serial**. Then click **Open**.
4. Plug the power supply into the wall. The board powers on and boot messages scroll in the terminal.
5. Wait until the messages stop at a login prompt (a line ending in `login:`). Press Enter if the screen
   stays blank.

## 4. First login and network

Official: [Step 5, boot Linux](https://xilinx.github.io/kria-apps-docs/kr260/linux_boot/ubuntu_24_04/build/html/docs/boot.html).

1. Log in with user `ubuntu`, password `ubuntu`.
2. You must change the password straight away: type the current password (`ubuntu`) once, then your new
   password twice. Nothing is shown while you type passwords; that's normal.
3. Find the board's network address:

   ```sh
   ip -br addr show eth1
   ```

   The output looks like `eth1   UP   192.168.1.65/24 fe80::.../64`. The address is the number before the
   `/`, here `192.168.1.65`.
   If `eth1` has no address, check the cable is in **J10D** (top right) and the router has DHCP.
4. Check internet access:

   ```sh
   ping -c 3 8.8.8.8
   ```

   You should see three replies.
5. **Recommended:** in your router's settings, give the board a **DHCP reservation** (a fixed address for
   its network card), so the address stays the same after reboots. The exact steps depend on the router.

If a command right after the first boot fails with `too early for operation, device not yet seeded`, the
system is still finishing its first-boot setup: wait a minute or two and try again (official Known Issues).

## 5. Log in over SSH

From now on you can work from a normal terminal on your PC instead of the serial console.

1. **PC:** open PowerShell, Git Bash, or any terminal, and run (with your board's address):

   ```sh
   ssh ubuntu@192.168.1.65
   ```

2. The first time, SSH asks whether to trust the board's key: type `yes`.
3. Enter the password you set in step 4. The prompt changes to something like `ubuntu@kria:~$`.

Keep the serial console open too: it still works if the network drops, and we ran the upgrade in step 6 from
it.

## 6. Update and install packages

Official: [Step 5, boot Linux](https://xilinx.github.io/kria-apps-docs/kr260/linux_boot/ubuntu_24_04/build/html/docs/boot.html)
(package section).

1. Add AMD's package sources (PPAs) and upgrade the system. This takes **10 to 20 minutes**:

   ```sh
   sudo add-apt-repository ppa:xilinx-apps --yes
   sudo add-apt-repository ppa:ubuntu-xilinx/default --yes
   sudo add-apt-repository ppa:xilinx-apps/xilinx-drivers --yes
   sudo apt update --yes && sudo apt upgrade --yes
   ```

   The official list also adds `ppa:lely/ppa`; that one is for the robotics apps and ReFIT doesn't need it.

   Prompts you may get during the upgrade:
   - `console-setup`: we kept the default (press Enter).
   - A `flash-kernel` question about a configuration file: choose **keep the local version currently
     installed** (official Known Issues).
   - If it stops with `flash-kernel: deferring update (trigger activated)` and
     `E: Sub-process /usr/bin/dpkg returned an error code (1)`: run `sudo apt upgrade --yes` again; it
     continues and completes (official Known Issues).

2. Reboot so the new kernel is used, then log in again (serial console or SSH) after a minute or two:

   ```sh
   sudo reboot
   ```

3. Install the tools ReFIT's board programs need: a C compiler and `make` (for the driver in step 7 and
   the timing program), NumPy (for the golden test), and `git` (to download the driver):

   ```sh
   sudo apt install --yes build-essential python3-numpy git
   ```

The board loads FPGA designs with `xmutil`. `fpgautil`, which older guides use, is not on this image.

## 7. Build and load the DMA buffer driver

**Why:** the accelerator reads its input from the board's memory (DDR) and writes its results back there.
It needs a block of memory that is physically contiguous and whose address the program can find. Linux
doesn't provide that by default, so we use a small open-source kernel module,
[u-dma-buf](https://github.com/ikwzm/udmabuf) (version 5.9.0).

1. Download and build it in your home folder (not `/tmp`, which is emptied on every reboot):

   ```sh
   cd ~
   git clone --depth 1 --branch v5.9.0 https://github.com/ikwzm/udmabuf.git u-dma-buf-v5.9.0
   cd u-dma-buf-v5.9.0
   make
   ```

   What you'll see, all normal:
   - `git` prints a note about a "detached HEAD": that just means it checked out the fixed version 5.9.0.
   - `make` ends with lines like `LD [M] .../u-dma-buf.ko` and
     `Skipping BTF generation for .../u-dma-buf.ko due to unavailability of vmlinux`. The BTF line is
     harmless.
   - Afterwards `ls *.ko` shows `u-dma-buf.ko`.

   The kernel headers `make` needs come with the image and the upgrade (package `linux-headers-xilinx`).
   If `make` still complains that `/lib/modules/.../build` doesn't exist, install them with
   `sudo apt install --yes linux-headers-$(uname -r)` and run `make` again.

2. Load it, asking for one 64 KB buffer named `udmabuf0`:

   ```sh
   sudo insmod u-dma-buf.ko udmabuf0=65536
   ```

3. Check it worked:

   ```sh
   ls /sys/class/u-dma-buf/
   cat /sys/class/u-dma-buf/udmabuf0/phys_addr
   ```

   The first command shows `udmabuf0`. The second shows the buffer's physical address,
   `0x0000000042dc0000` on our board. It must be **below `0x0000000080000000`** (2 GB): the accelerator
   can only reach the first 2 GB of memory, and the test programs refuse to run otherwise.
   `sudo dmesg | tail -5` also shows the address and ends with `u-dma-buf u-dma-buf.0: driver installed.`

**After every reboot** the module is gone. Load it again with:

```sh
sudo insmod ~/u-dma-buf-v5.9.0/u-dma-buf.ko udmabuf0=65536
```

## 8. Verify the board

Run each command; the board is ready when every row matches.

| What | Command | Expected | If not |
|---|---|---|---|
| Ubuntu version | `lsb_release -ds` | `Ubuntu 24.04.5 LTS` or newer | Step 6 upgrade didn't finish: run `sudo apt upgrade --yes` again |
| Kernel | `uname -r` | ends in `-xilinx`; ours: `6.8.0-1036-xilinx` | Reboot after the upgrade (step 6.2) |
| Internet | `ping -c 3 8.8.8.8` | 3 replies | Check the cable is in J10D and the router |
| FPGA manager | `cat /sys/class/fpga_manager/fpga0/state` | `operating` | Reboot; if it persists, see the official Known Issues |
| Kria app manager | `sudo xmutil listapps` | a table where `k26-starter-kits` has slot `0->0` (that means loaded) | Step 6 PPAs missing: rerun step 6.1 |
| Power monitor | `cat /sys/class/hwmon/hwmon*/name` | one line is `ina260_u14` | Needed only for power measurements |
| DMA buffer | `cat /sys/class/u-dma-buf/udmabuf0/phys_addr` | below `0x0000000080000000`; ours: `0x0000000042dc0000` | Step 7: load the module again (it's gone after a reboot) |

Our board after these steps: Ubuntu 24.04.5, kernel `6.8.0-1036-xilinx`, `xmutil` 1.2.1, `dfx-mgr` 2026.1,
XRT 2.18.0. On 2026-11-27 we ran steps 7 and 8 again exactly as written, on a freshly powered-on board, and
every row matched.

The board is ready. To load and test the accelerator, continue with [board/README.md](../board/README.md).

## 9. Optional: SSH key login

Lets you log in without typing the password, which scripts and automated runs need. Everything above works
without it.

1. **PC:** create a key. In Git Bash, or in PowerShell with `C:\Windows\System32\OpenSSH\ssh-keygen.exe`
   if `ssh-keygen` isn't found. Press Enter at both passphrase prompts for no passphrase.

   ```sh
   ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519_kr260
   ```

2. **PC:** show the public key and copy the whole line (it starts with `ssh-ed25519`):

   ```sh
   cat ~/.ssh/id_ed25519_kr260.pub
   ```

3. **Board:** paste it into the list of allowed keys (replace the text between the quotes with your line):

   ```sh
   mkdir -p ~/.ssh && chmod 700 ~/.ssh
   echo 'ssh-ed25519 AAAA...paste here... user@pc' >> ~/.ssh/authorized_keys
   chmod 600 ~/.ssh/authorized_keys
   ```

   Paste it this way rather than piping the file from Windows PowerShell 5.1
   (`type key.pub | ssh ...`): for us that wrote an empty `authorized_keys`.

4. **PC:** add this block to `~/.ssh/config` (create the file if needed; in Windows it's
   `C:\Users\<you>\.ssh\config`), with your board's address:

   ```text
   Host kr260
     HostName 192.168.1.65
     User ubuntu
     IdentityFile ~/.ssh/id_ed25519_kr260
     IdentitiesOnly yes
   ```

5. **PC:** `ssh kr260` now logs in without a password.

For scripts that also need `sudo` without a password prompt, we added the line
`ubuntu ALL=(ALL) NOPASSWD:ALL` as the file `/etc/sudoers.d/90-refit-nopasswd` and checked it with
`sudo visudo -c` (it must report "parsed OK"). Do this only on a lab board on a private network.

## 10. Optional: boot firmware

The board has boot firmware in on-board flash, separate from the SD card. Ours came with version 1.02, and
everything in this guide worked on it, so updating is optional. If you want to update, follow
[official Step 4](https://xilinx.github.io/kria-apps-docs/kr260/linux_boot/ubuntu_24_04/build/html/docs/fwupdate.html).
What we did:

1. `sudo apt install --yes kria-k26-bootfw`. Its version `1.6ubuntu1` ships firmware 1.06
   (`BOOT-k26-smk-v1.06.bin`; `dpkg -L kria-k26-bootfw` shows where the file is). The wiki lists a newer
   1.08 that isn't in the Ubuntu package.
2. `sudo xmutil bootfw_update -i <path to the .bin file>`, then `sudo reboot`. The board has two firmware
   slots (A and B); this writes the inactive one (B for us) and boots from it.
3. After the reboot: `sudo xmutil bootfw_update -v` marks the new firmware as good, and
   `sudo xmutil bootfw_status` shows both slots bootable. Slot A keeps the old version as a fallback.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| No COM port appears on the PC | Charge-only USB cable (try another), or the FTDI driver is missing (<https://ftdichip.com/drivers/vcp-drivers/>) |
| Several COM ports, unsure which | Official: the second-numbered of the four. On our PC only one appeared, and it was the console |
| Garbled characters in the terminal | Wrong speed: set 115200 baud, 8 data bits, 1 stop bit, no parity, no flow control |
| Blank terminal after power-on | Press Enter; check the COM port; make sure the board has power and the SD card is in J11 |
| Board doesn't boot an SD card that worked in another Kria board | The image locks to the first board it boots on (official Known Issues): write a fresh card |
| `too early for operation, device not yet seeded` | First-boot setup still running: wait a minute or two, retry |
| `eth1` has no address | Cable must be in J10D (top right); check the router's DHCP |
| `dpkg returned an error code (1)` during the upgrade | Run `sudo apt upgrade --yes` again |
| `fpgautil: command not found` | Not on this image; use `xmutil` |
| `xmutil platformstats` is an invalid choice | The command is `xmutil xlnx_platformstats` |
| `/sys/class/u-dma-buf/udmabuf0` missing | Module not loaded since the last reboot (step 7) |
| `ssh kr260` still asks for a password | `authorized_keys` is empty or wrong: paste the key on the board (step 9) |
