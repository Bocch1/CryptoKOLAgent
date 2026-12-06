using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Windows.Forms;

internal sealed class ResearchLauncher : Form
{
    private readonly string project = AppDomain.CurrentDomain.BaseDirectory;
    private readonly ComboBox languages = new ComboBox();
    private readonly Button start = new Button();
    private readonly Label status = new Label();
    private readonly Timer timer = new Timer();
    private Process api;
    private Process worker;
    private DateTime deadline;
    private string language;
    private string url;

    [STAThread]
    private static int Main(string[] args)
    {
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        using (var launcher = new ResearchLauncher())
        {
            if (args.Length == 2 && args[0] == "--verify" && (args[1] == "en" || args[1] == "zh-CN"))
                return launcher.Verify(args[1]);
            if (args.Length != 0) return 2;
            Application.Run(launcher);
            return 0;
        }
    }

    private ResearchLauncher()
    {
        Text = "CryptoKOLAgent";
        ClientSize = new Size(405, 186);
        MinimumSize = new Size(421, 225);
        StartPosition = FormStartPosition.CenterScreen;
        Font = new Font("Segoe UI", 10);

        var title = new Label { Text = "启动语言 / Startup language", AutoSize = true, Location = new Point(24, 20) };
        languages.DropDownStyle = ComboBoxStyle.DropDownList;
        languages.Location = new Point(24, 54);
        languages.Size = new Size(224, 32);
        languages.Items.AddRange(new object[] { "简体中文", "English" });
        languages.SelectedIndex = 0;
        start.Text = "启动 / Start";
        start.Location = new Point(261, 52);
        start.Size = new Size(119, 34);
        start.Click += StartClicked;
        AcceptButton = start;
        status.Location = new Point(24, 105);
        status.Size = new Size(357, 66);
        status.Text = "所选语言用于工作台与 AI 解释。\nApplies to the workspace and AI explanations.";
        Controls.AddRange(new Control[] { title, languages, start, status });

        timer.Interval = 500;
        timer.Tick += CheckStartup;
        FormClosed += delegate { timer.Dispose(); StopServices(); };
    }

    private void StartClicked(object sender, EventArgs args)
    {
        if (api != null)
        {
            OpenBrowser();
            return;
        }
        language = languages.SelectedIndex == 1 ? "en" : "zh-CN";
        try
        {
            StartServices(language);
            languages.Enabled = start.Enabled = false;
            status.Text = Message("正在启动本地服务…", "Starting local services…");
            deadline = DateTime.UtcNow.AddSeconds(30);
            timer.Start();
        }
        catch (Exception error) { StartupFailed(error.Message); }
    }

    private void CheckStartup(object sender, EventArgs args)
    {
        if (api.HasExited || worker.HasExited || DateTime.UtcNow >= deadline)
        {
            StartupFailed(Message("本地服务未能启动。请确认所用 Python 已安装项目依赖。",
                                  "Local services could not start. Check that Python has the project dependencies."));
            return;
        }
        if (!ServicesReady()) return;
        timer.Stop();
        start.Enabled = true;
        start.Text = Message("打开工作台", "Open workspace");
        status.Text = url + "/research\n" + Message("关闭此窗口可停止此次启动的服务。", "Close this window to stop this session.");
        OpenBrowser();
    }

    private void OpenBrowser()
    {
        try { Process.Start(new ProcessStartInfo(url + "/research") { UseShellExecute = true }); }
        catch (System.ComponentModel.Win32Exception) { status.Text = url + "/research"; }
    }

    private void StartupFailed(string detail)
    {
        timer.Stop();
        StopServices();
        start.Enabled = languages.Enabled = true;
        status.Text = detail;
    }

    private int Verify(string choice)
    {
        try
        {
            StartServices(choice);
            var limit = DateTime.UtcNow.AddSeconds(20);
            while (DateTime.UtcNow < limit && !api.HasExited && !worker.HasExited)
            {
                if (ServicesReady()) return 0;
                System.Threading.Thread.Sleep(150);
            }
            return 3;
        }
        catch (Exception) { return 4; }
        finally { StopServices(); }
    }

    private bool ServicesReady()
    {
        return IsReady("/research", language) && IsReady("/api/v1/research/ready", null);
    }

    private bool IsReady(string path, string expectedLanguage)
    {
        try
        {
            var request = (HttpWebRequest)WebRequest.Create(url + path);
            request.Proxy = null;
            request.Timeout = 400;
            using (var response = (HttpWebResponse)request.GetResponse())
                return response.StatusCode == HttpStatusCode.OK &&
                    (expectedLanguage == null || response.Headers["Content-Language"] == expectedLanguage);
        }
        catch (WebException) { return false; }
    }

    private void StartServices(string choice)
    {
        language = choice;
        if (!File.Exists(Path.Combine(project, "pyproject.toml")))
            throw new InvalidOperationException(Message("请从 CryptoKOLAgent 项目目录启动。", "Run this executable from the CryptoKOLAgent project root."));
        int port;
        var listener = new TcpListener(IPAddress.Loopback, 8770);
        try { listener.Start(); }
        catch (SocketException) { listener = new TcpListener(IPAddress.Loopback, 0); listener.Start(); }
        try { port = ((IPEndPoint)listener.LocalEndpoint).Port; }
        finally { listener.Stop(); }
        url = "http://127.0.0.1:" + port;
        string python = ResolvePython();
        api = Launch(python, "api --port " + port);
        worker = Launch(python, "worker");
    }

    private Process Launch(string python, string command)
    {
        var info = new ProcessStartInfo(python, "-B -m cryptokolagent.interfaces.cli.research " + command) {
            WorkingDirectory = project, UseShellExecute = false, CreateNoWindow = true
        };
        info.EnvironmentVariables["CKA_LANGUAGE"] = language;
        info.EnvironmentVariables["PYTHONPATH"] = Path.Combine(project, "src") + Path.PathSeparator + project;
        return Process.Start(info);
    }

    private string ResolvePython()
    {
        string configured = Environment.GetEnvironmentVariable("CKA_PYTHON");
        if (!String.IsNullOrWhiteSpace(configured)) return configured;
        string venv = Path.Combine(project, ".venv", "Scripts", "python.exe");
        if (File.Exists(venv)) return venv;
        string conda = Environment.GetEnvironmentVariable("CONDA_PREFIX");
        if (!String.IsNullOrEmpty(conda) && File.Exists(Path.Combine(conda, "python.exe")))
            return Path.Combine(conda, "python.exe");
        string home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        string miniconda = Path.Combine(home, "miniconda3", "python.exe");
        return File.Exists(miniconda) ? miniconda : "python.exe";
    }

    private string Message(string chinese, string english) { return language == "en" ? english : chinese; }

    private void StopServices()
    {
        Stop(api);
        Stop(worker);
        api = worker = null;
    }

    private static void Stop(Process process)
    {
        if (process == null) return;
        try { if (!process.HasExited) process.Kill(); }
        catch (InvalidOperationException) { }
        catch (System.ComponentModel.Win32Exception) { }
        finally { process.Dispose(); }
    }
}
