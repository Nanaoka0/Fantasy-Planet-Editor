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

    [DllImport("user32.dll")]
    static extern bool ClientToScreen(IntPtr h, ref POINT p);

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

        GetWindowRect(hwnd, out wr);
        GetClientRect(hwnd, out cr);

        // PrintWindow 从窗口左上角开始画「整窗」（含标题栏和边框），
        // 之前按客户区尺寸建位图，内容整体下移一整个标题栏高度、底部被裁掉。
        // 现在按整窗尺寸建位图，再裁出客户区。
        int winW = Math.Max(wr.Right - wr.Left, 1);
        int winH = Math.Max(wr.Bottom - wr.Top, 1);

        POINT origin = new POINT();
        ClientToScreen(hwnd, ref origin);
        int offX = Math.Max(origin.X - wr.Left, 0);
        int offY = Math.Max(origin.Y - wr.Top, 0);

        int w = Math.Max(cr.Right - cr.Left, 1);
        int ht = Math.Max(cr.Bottom - cr.Top, 1);
        // 裁剪框必须落在位图内，否则 Clone 会抛异常。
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
}
