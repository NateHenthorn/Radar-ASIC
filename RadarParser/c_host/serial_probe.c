// serial_probe.c - minimal COM port probe for Windows (with DTR/RTS pulse + optional send)
// Build: gcc serial_probe.c -O2 -Wall -Wextra -o serial_probe.exe
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static void dump_hex_ascii(const uint8_t* b, size_t n) {
    const size_t per = 16;
    for (size_t i = 0; i < n; i += per) {
        size_t line = (n - i < per) ? (n - i) : per;

        // hex
        printf("%08zu  ", i);
        for (size_t j = 0; j < per; j++) {
            if (j < line) printf("%02X ", b[i + j]);
            else printf("   ");
        }

        // ascii
        printf(" |");
        for (size_t j = 0; j < line; j++) {
            uint8_t c = b[i + j];
            if (c >= 32 && c <= 126) putchar((char)c);
            else putchar('.');
        }
        printf("|\n");
    }
}

static void print_modem_status(HANDLE h) {
    DWORD ms = 0;
    if (!GetCommModemStatus(h, &ms)) {
        printf("[modem] GetCommModemStatus failed\n");
        return;
    }
    printf("[modem] CTS=%d DSR=%d RING=%d RLSD(DCD)=%d\n",
           (ms & MS_CTS_ON) ? 1 : 0,
           (ms & MS_DSR_ON) ? 1 : 0,
           (ms & MS_RING_ON) ? 1 : 0,
           (ms & MS_RLSD_ON) ? 1 : 0);
}

static void pulse_dtr_rts(HANDLE h, DWORD pulse_ms) {
    // Some devices need a “kick” or reset pulse.
    EscapeCommFunction(h, CLRDTR);
    EscapeCommFunction(h, CLRRTS);
    Sleep(pulse_ms);
    EscapeCommFunction(h, SETDTR);
    EscapeCommFunction(h, SETRTS);
    Sleep(10);
}

static void drain_and_show_queue(HANDLE h) {
    DWORD errs = 0;
    COMSTAT st = {0};
    if (ClearCommError(h, &errs, &st)) {
        printf("[queue] in=%lu out=%lu errs=0x%08lX\n",
               (unsigned long)st.cbInQue,
               (unsigned long)st.cbOutQue,
               (unsigned long)errs);
    }
}

int main(int argc, char** argv) {
    const char* port = (argc > 1) ? argv[1] : "COM3";
    int baud = (argc > 2) ? atoi(argv[2]) : 115200;
    int seconds = (argc > 3) ? atoi(argv[3]) : 5;
    const char* send_ascii = (argc > 4) ? argv[4] : NULL;

    if (seconds <= 0) seconds = 5;

    char path[64];
    snprintf(path, sizeof(path), "\\\\.\\%s", port);

    HANDLE h = CreateFileA(path,
                           GENERIC_READ | GENERIC_WRITE,
                           0, NULL, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, NULL);
    if (h == INVALID_HANDLE_VALUE) {
        DWORD e = GetLastError();
        printf("Failed to open %s (err=%lu)\n", path, (unsigned long)e);
        printf("Tip: close Infineon GUI or anything using the port.\n");
        return 1;
    }

    // Optional buffer sizes (helps with bursts)
    SetupComm(h, 1 << 20, 1 << 20); // 1MB in/out

    // Configure port
    DCB dcb = {0};
    dcb.DCBlength = sizeof(dcb);
    if (!GetCommState(h, &dcb)) {
        printf("GetCommState failed\n");
        CloseHandle(h);
        return 1;
    }

    dcb.BaudRate = (DWORD)baud;
    dcb.ByteSize = 8;
    dcb.Parity   = NOPARITY;
    dcb.StopBits = ONESTOPBIT;
    dcb.fBinary  = TRUE;

    // No flow control by default (common case)
    dcb.fOutxCtsFlow = FALSE;
    dcb.fOutxDsrFlow = FALSE;
    dcb.fDtrControl  = DTR_CONTROL_ENABLE;
    dcb.fRtsControl  = RTS_CONTROL_ENABLE;
    dcb.fOutX = FALSE;
    dcb.fInX  = FALSE;

    if (!SetCommState(h, &dcb)) {
        printf("SetCommState failed (baud=%d)\n", baud);
        CloseHandle(h);
        return 1;
    }

    // Timeouts: allow ReadFile() to return periodically
    COMMTIMEOUTS to = {0};
    to.ReadIntervalTimeout = 50;
    to.ReadTotalTimeoutConstant = 200;
    to.ReadTotalTimeoutMultiplier = 10;
    to.WriteTotalTimeoutConstant = 200;
    to.WriteTotalTimeoutMultiplier = 10;
    SetCommTimeouts(h, &to);

    PurgeComm(h, PURGE_RXCLEAR | PURGE_TXCLEAR);

    printf("Opened %s @ %d baud.\n", port, baud);
    print_modem_status(h);

    // DTR/RTS pulse can wake/reset some devices
    printf("[probe] pulsing DTR/RTS...\n");
    pulse_dtr_rts(h, 100);
    print_modem_status(h);

    // Optional: send a string (many devices need a “start” command)
    if (send_ascii && send_ascii[0]) {
        DWORD wrote = 0;
        printf("[tx] sending ASCII: \"%s\"\n", send_ascii);
        if (!WriteFile(h, send_ascii, (DWORD)strlen(send_ascii), &wrote, NULL)) {
            printf("[tx] WriteFile failed\n");
        } else {
            printf("[tx] wrote %lu bytes\n", (unsigned long)wrote);
        }
        FlushFileBuffers(h);
    }

    printf("Reading for ~%d seconds... (Ctrl+C to stop)\n", seconds);

    DWORD start = GetTickCount();
    uint8_t buf[4096];
    size_t total = 0;

    while ((GetTickCount() - start) < (DWORD)(seconds * 1000)) {
        drain_and_show_queue(h);

        DWORD got = 0;
        if (!ReadFile(h, buf, (DWORD)sizeof(buf), &got, NULL)) {
            printf("ReadFile failed\n");
            break;
        }
        if (got) {
            total += got;
            printf("\n--- got %lu bytes (total=%zu) ---\n", (unsigned long)got, total);

            size_t show = (got < 256) ? got : 256;
            dump_hex_ascii(buf, show);
        }
        Sleep(10);
    }

    if (total == 0) {
        printf("\nNo bytes received.\n");
        printf("This usually means either:\n");
        printf("  1) the device requires a command to start streaming (try sending \"start\\n\"), or\n");
        printf("  2) it isn't a plain serial stream (needs vendor protocol/library), or\n");
        printf("  3) wrong port / baud / flow control.\n");
        printf("\nTry:\n");
        printf("  serial_probe.exe %s %d 5 \"start\\n\"\n", port, baud);
        printf("  serial_probe.exe %s %d 5 \"\\n\"\n", port, baud);
        printf("  serial_probe.exe %s %d 5 \"?\\n\"\n", port, baud);
    } else {
        printf("\nDone. Total bytes=%zu\n", total);
    }

    CloseHandle(h);
    return 0;
}
