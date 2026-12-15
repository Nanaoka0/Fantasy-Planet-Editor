using System;
using System.Drawing;
using System.Drawing.Imaging;
using System.Runtime.InteropServices;
using System.Threading;

/// Window capture helper.
///
/// Deliberately does **not** touch the real mouse cursor or the foreground
/// window: screenshots are taken with PrintWindow (so they work while the
/// editor is covered), and the editor's own brush cursor is positioned by the
/// app itself (`FPE_CURSOR`), not by moving the pointer.
public class Cap32
{
    [DllImport("user32.dll")]
    static extern bool PrintWindow(IntPtr h, IntPtr hdc, uint flags);

    [DllImport("user32.dll")]
    static extern bool GetClientRect(IntPtr h, out RECT r);

    [DllImport("user32.dll")]
    static extern bool GetWindowRect(IntPtr h, out RECT r);

    [DllImport("user32.dll")]
    static extern bool ClientToScreen(IntPtr h, ref POINT p);

    [DllImport("user32.dll")]
    static extern bool SetWindowPos(IntPtr h, IntPtr after, int x, int y, int cx, int cy, uint flags);

    const uint SWP_NOZORDER = 0x0004;
    const uint SWP_NOACTIVATE = 0x0010;
    const uint SWP_NOMOVE = 0x0002;
    const uint SWP_NOSIZE = 0x0001;

    static readonly IntPtr HWND_BOTTOM = (IntPtr)1;

    public struct RECT
    {
        public int Left;
        public int Top;
        public int Right;
        public int Bottom;
    }

    public struct POINT
    {
        public int X;
        public int Y;
    }

    /// Resize the client area to clientW x clientH without activating or
    /// raising the window.
    public static void Resize(IntPtr hwnd, int clientW, int clientH)
    {
        RECT wr;
        RECT cr;
        GetWindowRect(hwnd, out wr);
        GetClientRect(hwnd, out cr);

        int frameW = (wr.Right - wr.Left) - (cr.Right - cr.Left);
        int frameH = (wr.Bottom - wr.Top) - (cr.Bottom - cr.Top);

        SetWindowPos(hwnd, IntPtr.Zero, wr.Left, wr.Top,
            clientW + frameW, clientH + frameH,
            SWP_NOZORDER | SWP_NOACTIVATE);
    }

    /// Push the window to the bottom of the z-order: screenshots and scripted
    /// runs never cover the user's work.
    public static void SendToBottom(IntPtr hwnd)
    {
        SetWindowPos(hwnd, HWND_BOTTOM, 0, 0, 0, 0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE);
    }

    /// Capture the window even when it is covered by other windows.
    public static string Capture(IntPtr hwnd, string path)
    {
        RECT wr;
        RECT cr;
        GetWindowRect(hwnd, out wr);
        GetClientRect(hwnd, out cr);

        int winW = Math.Max(wr.Right - wr.Left, 1);
        int winH = Math.Max(wr.Bottom - wr.Top, 1);

        POINT origin = new POINT();
        ClientToScreen(hwnd, ref origin);
        int offX = Math.Max(origin.X - wr.Left, 0);
        int offY = Math.Max(origin.Y - wr.Top, 0);

        int w = Math.Max(cr.Right - cr.Left, 1);
        int ht = Math.Max(cr.Bottom - cr.Top, 1);
        // The crop must stay inside the bitmap or Clone throws.
        w = Math.Min(w, winW - offX);
        ht = Math.Min(ht, winH - offY);

        using (Bitmap full = new Bitmap(winW, winH))
        {
            using (Graphics g = Graphics.FromImage(full))
            {
                IntPtr hdc = g.GetHdc();
                bool ok = PrintWindow(hwnd, hdc, 2);
                g.ReleaseHdc(hdc);

                using (Bitmap bmp = full.Clone(
                    new Rectangle(offX, offY, w, ht), full.PixelFormat))
                {
                    bmp.Save(path, ImageFormat.Png);
                    return "captured " + path + " " + w + "x" + ht
                        + " off=" + offX + "," + offY + " printwindow=" + ok;
                }
            }
        }
    }

    /// Resize, let the frames settle, then capture. `mouseX/mouseY` are kept
    /// for call-site compatibility; the app positions its own brush cursor
    /// from `FPE_CURSOR`, so nothing is posted or moved here.
    public static string Shoot(IntPtr hwnd, int clientW, int clientH, string path,
        int mouseX = -1, int mouseY = -1)
    {
        Resize(hwnd, clientW, clientH);
        Thread.Sleep(300);
        // Second pass: the frame size can settle after the first MoveWindow.
        Resize(hwnd, clientW, clientH);
        Thread.Sleep(mouseX >= 0 && mouseY >= 0 ? 1200 : 1500);
        return Capture(hwnd, path);
    }
}
