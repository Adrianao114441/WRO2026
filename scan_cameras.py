"""
Find the cameras on this machine - both normal webcams and the USB thermal
module - and say which is which.

Why this is not just a VideoCapture loop
----------------------------------------
The previous version only printed a camera when cap.read() returned a
frame. The thermal module in temperature mode is precisely a camera that
OPENS but returns no frame (Windows rejects its odd-sized combined
frames), so the old scan hid the one device you were looking for. Anything
that opens is reported here, frame or no frame.

The thermal module may also not appear as a webcam at all: once the WinUSB
driver is bound to it, it leaves the Windows camera list entirely and is
reachable only over libusb. So this checks libusb too, and reports which
of the three states the module is in.

Usage:
    python scan_cameras.py
    python scan_cameras.py --save     # also write a .png per working webcam
"""

import argparse
import os

os.environ["OPENCV_LOG_LEVEL"] = "FATAL"  # hide the noisy backend warnings

import cv2

THERMAL_VID, THERMAL_PID = 0x2BDF, 0x0102
BACKENDS = [("DSHOW", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF)]


def scan_webcams(max_index=6, save=False):
    print("Windows camera devices")
    print("-" * 62)
    found = 0
    for name, backend in BACKENDS:
        for index in range(max_index):
            cap = cv2.VideoCapture(index, backend)
            if not cap.isOpened():
                cap.release()
                continue
            found += 1
            ok, frame = cap.read()
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if ok and frame is not None:
                h, w = frame.shape[:2]
                print(f"  {name} index {index}: {w}x{h}, delivers frames")
                if save:
                    path = f"{name}_{index}.png"
                    cv2.imwrite(path, frame)
                    print(f"      saved {path}")
            else:
                # The interesting case, and the one the old scan dropped.
                print(f"  {name} index {index}: opens, advertises {width}x{height}, "
                      f"but delivers NO frames")
                print("      ^ this is how the thermal module looks when Windows holds")
                print("        it but cannot decode its temperature+picture frames")
            cap.release()
    if not found:
        print("  (none)")
    print()


def windows_driver():
    """
    Ask Windows which driver service currently owns the thermal module.

    This is the single most useful fact when the camera will not open, and
    libusb cannot tell you it: libusb only reports that claiming failed,
    not who is holding the device instead. The service name says plainly
    whether Zadig has been applied yet.

        usbvideo  - the stock Windows UVC driver. Zadig NOT applied.
        WinUSB    - what we want; libusb can claim the interfaces.
        usbccgp   - the composite parent. Normal, and not the one to replace.
    """
    import subprocess
    script = (
        "Get-PnpDevice | Where-Object { $_.InstanceId -like '*VID_2BDF*' } | "
        "ForEach-Object { $s = (Get-PnpDeviceProperty -InstanceId $_.InstanceId "
        "-KeyName 'DEVPKEY_Device_Service' -ErrorAction SilentlyContinue).Data; "
        "\"$($_.FriendlyName)|$s\" }"
    )
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    entries = []
    for line in out.stdout.splitlines():
        if "|" in line:
            name, _, service = line.partition("|")
            entries.append((name.strip(), service.strip()))
    return entries or None


def report_driver_state():
    entries = windows_driver()
    if not entries:
        return
    print("  Windows driver currently bound:")
    functions = []
    for name, service in entries:
        print(f"    {name}: {service or '(none)'}")
        if service.lower() != "usbccgp":
            functions.append((name, service.lower()))
    if any(service == "winusb" for _, service in functions):
        print("    -> WinUSB is applied.")
    elif any(service == "usbvideo" for _, service in functions):
        print("    -> usbvideo is the stock Windows UVC driver, so Zadig has NOT")
        print("       been applied yet. In Zadig pick the entry named 'UVC Camera'")
        print("       (the MI_00 function), NOT 'USB Composite Device'.")
    print()


def scan_thermal():
    print("Thermal module over libusb (2bdf:0102)")
    print("-" * 62)
    try:
        import libusb_package
        import usb.util
    except ImportError as e:
        print(f"  Cannot check: {e}")
        print("  Run: uv add pyusb libusb-package")
        return

    dev = libusb_package.find(idVendor=THERMAL_VID, idProduct=THERMAL_PID)
    if dev is None:
        print("  NOT FOUND on the USB bus.")
        print("  The camera is unplugged, powered off, or on a port that is not")
        print("  enumerating. Replug it and run this again.")
        return

    print("  Present on the USB bus.")
    try:
        print(f"  device class 0x{dev.bDeviceClass:02x}, "
              f"{dev[0].bNumInterfaces} interface(s)")
        for intf in dev[0]:
            kind = {0x01: "VideoControl", 0x02: "VideoStreaming"}.get(
                intf.bInterfaceSubClass, f"subclass 0x{intf.bInterfaceSubClass:02x}")
            eps = ", ".join(f"0x{ep.bEndpointAddress:02x}" for ep in intf) or "none"
            print(f"    interface {intf.bInterfaceNumber}: {kind}, endpoints {eps}")
    except Exception as e:
        print(f"  (could not read descriptors fully: {e})")
    print()
    report_driver_state()

    # The decisive test. Reading descriptors above works through Windows'
    # own driver stack, so it succeeds either way and proves nothing.
    # CLAIMING an interface only succeeds when WinUSB is actually bound.
    claimable = []
    for number in (0, 1):
        try:
            usb.util.claim_interface(dev, number)
            usb.util.release_interface(dev, number)
            claimable.append(number)
        except Exception:
            pass

    print()
    if len(claimable) == 2:
        print("  READY - both interfaces claim successfully, WinUSB is bound.")
        print("  Run: uv run python thermal_camera.py")
    elif claimable:
        print(f"  PARTIAL - only interface(s) {claimable} can be claimed.")
        print("  WinUSB is bound to some but not all interfaces. In Zadig, tick")
        print("  Options -> List All Devices, then install WinUSB on BOTH the")
        print("  VideoControl and VideoStreaming entries for USB ID 2BDF 0102.")
    else:
        print("  NOT USABLE - present, but no interface can be claimed")
        print("  ('Entity not found' means no WinUSB driver is bound to it).")
        print()
        print("  One-time fix with Zadig (https://zadig.akeo.ie):")
        print("    1. Run Zadig as Administrator.")
        print("    2. Options -> List All Devices.")
        print("    3. In the dropdown pick 'UVC Camera' with USB ID 2BDF 0102.")
        print("       Do NOT pick 'USB Composite Device' - that is the parent")
        print("       (usbccgp) and replacing it will not give libusb access.")
        print("       UVC groups both interfaces into the one MI_00 function,")
        print("       so this single entry covers VideoControl and VideoStreaming.")
        print("    4. Choose WinUSB in the target box, then click Replace Driver.")
        print("    5. Unplug and replug the camera, then run this again.")
        print()
        print("  If this worked before and stopped: 'Uninstall device' in Device")
        print("  Manager and some Windows updates undo the WinUSB binding. That")
        print("  is the most likely cause, and step 1-5 restores it.")


def main():
    parser = argparse.ArgumentParser(
        description="List webcams and report the thermal module's driver state.")
    parser.add_argument("--save", action="store_true",
                        help="Write a .png for each webcam that delivers frames.")
    parser.add_argument("--max-index", type=int, default=6,
                        help="Highest camera index to probe (default 6).")
    args = parser.parse_args()
    scan_webcams(args.max_index, args.save)
    scan_thermal()


if __name__ == "__main__":
    main()
