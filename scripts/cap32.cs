using System;
using System.Drawing;
using System.Drawing.Imaging;
using System.Runtime.InteropServices;
using System.Threading;

/// 窗口抓图辅助：调整客户区尺寸，然后用 PrintWindow（被遮挡也能抓到内容）存成 PNG。
public class Cap32
{
    [DllImport("user32.dll")]
    static extern bool PrintWindow(IntPtr h, IntPtr hdc, uint flags);

    [DllImport("user32.dll")]
    static extern bool GetClientRect(IntPtr h, out RECT r);

    [DllImport("user32.dll")]
    static extern bool GetWindowRect(IntPtr h, out RECT r);

    [DllImport("user32.dll")]
    static extern bool MoveWindow(IntPtr h, int x, int y, int cx, int cy, bool repaint);

    public struct RECT
    {
        public int Left;
        public int Top;
        public int Right;
        public int Bottom;
    }

    public static string Shoot(IntPtr hwnd, int clientW, int clientH, string path)
    {
        RECT wr;
        RECT cr;
        GetWindowRect(hwnd, out wr);
        GetClientRect(hwnd, out cr);

        int frameW = (wr.Right - wr.Left) - (cr.Right - cr.Left);
        int frameH = (wr.Bottom - wr.Top) - (cr.Bottom - cr.Top);

        MoveWindow(hwnd, 40, 40, clientW + frameW, clientH + frameH, true);
        Thread.Sleep(1500);

        GetClientRect(hwnd, out cr);
        int w = Math.Max(cr.Right - cr.Left, 1);
        int ht = Math.Max(cr.Bottom - cr.Top, 1);

        using (Bitmap bmp = new Bitmap(w, ht))
        {
            using (Graphics g = Graphics.FromImage(bmp))
            {
                IntPtr hdc = g.GetHdc();
                bool ok = PrintWindow(hwnd, hdc, 2);
                g.ReleaseHdc(hdc);
                bmp.Save(path, ImageFormat.Png);
                return "captured " + path + " " + w + "x" + ht + " printwindow=" + ok;
            }
        }
    }
}
