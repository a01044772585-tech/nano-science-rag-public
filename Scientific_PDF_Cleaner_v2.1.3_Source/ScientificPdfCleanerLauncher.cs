using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Text;
using System.Threading;
using System.Windows.Forms;

internal sealed class CleanerForm : Form
{
    private readonly string root;
    private readonly string runner;
    private readonly string results;
    private readonly Button chooseButton;
    private readonly Label statusLabel;
    private readonly TextBox logBox;

    internal CleanerForm(string projectRoot)
    {
        root = projectRoot;
        runner = Path.Combine(root, "run_stage1.ps1");
        results = Path.Combine(root, "data", "stage1");

        Text = "Scientific PDF Cleaner v2.2.0";
        StartPosition = FormStartPosition.CenterScreen;
        ClientSize = new Size(850, 570);
        MinimumSize = new Size(700, 450);
        Font = new Font("Microsoft YaHei UI", 9F);

        Label title = new Label();
        title.Text = "科研 PDF 清洗与切片";
        title.Font = new Font("Microsoft YaHei UI", 18F, FontStyle.Bold);
        title.AutoSize = true;
        title.Location = new Point(20, 18);
        Controls.Add(title);

        Label description = new Label();
        description.Text = "MinerU 转换 → 保守清洗 → 摘要弱指导单层切片 → NER 就绪输出";
        description.AutoSize = true;
        description.Location = new Point(23, 58);
        Controls.Add(description);

        chooseButton = new Button();
        chooseButton.Text = "选择 PDF 并开始";
        chooseButton.Size = new Size(150, 36);
        chooseButton.Location = new Point(23, 90);
        chooseButton.Click += ChooseFiles;
        Controls.Add(chooseButton);

        Button openButton = new Button();
        openButton.Text = "打开结果文件夹";
        openButton.Size = new Size(140, 36);
        openButton.Location = new Point(183, 90);
        openButton.Click += OpenResults;
        Controls.Add(openButton);

        statusLabel = new Label();
        statusLabel.Text = "准备就绪，请选择一个或多个 PDF。";
        statusLabel.Location = new Point(23, 140);
        statusLabel.Size = new Size(800, 28);
        Controls.Add(statusLabel);

        logBox = new TextBox();
        logBox.Multiline = true;
        logBox.ReadOnly = true;
        logBox.ScrollBars = ScrollBars.Both;
        logBox.WordWrap = false;
        logBox.Font = new Font("Consolas", 9.5F);
        logBox.Location = new Point(23, 172);
        logBox.Size = new Size(803, 375);
        logBox.Anchor = AnchorStyles.Top | AnchorStyles.Bottom | AnchorStyles.Left | AnchorStyles.Right;
        Controls.Add(logBox);
    }

    private void ChooseFiles(object sender, EventArgs args)
    {
        if (!File.Exists(runner))
        {
            MessageBox.Show(this, "缺少运行脚本：" + runner, "启动失败", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return;
        }

        using (OpenFileDialog dialog = new OpenFileDialog())
        {
            dialog.Title = "选择一个或多个科研 PDF";
            dialog.Filter = "PDF files (*.pdf)|*.pdf";
            dialog.Multiselect = true;
            dialog.CheckFileExists = true;
            if (dialog.ShowDialog(this) != DialogResult.OK) return;

            chooseButton.Enabled = false;
            string[] files = dialog.FileNames;
            Thread worker = new Thread(delegate() { RunFiles(files); });
            worker.IsBackground = true;
            worker.Start();
        }
    }

    private void RunFiles(string[] files)
    {
        int successes = 0;
        int failures = 0;
        for (int index = 0; index < files.Length; index++)
        {
            string pdf = files[index];
            SetStatus("正在处理 " + (index + 1) + "/" + files.Length + "：" + Path.GetFileName(pdf));
            AppendLog(Environment.NewLine + new string('=', 72) + Environment.NewLine);
            AppendLog("[" + (index + 1) + "/" + files.Length + "] " + pdf + Environment.NewLine);

            ProcessStartInfo info = new ProcessStartInfo();
            info.FileName = "powershell.exe";
            info.Arguments = "-NoProfile -NonInteractive -ExecutionPolicy Bypass -File \"" + runner + "\" -PdfPath \"" + pdf + "\"";
            info.WorkingDirectory = root;
            info.UseShellExecute = false;
            info.CreateNoWindow = true;
            info.RedirectStandardOutput = true;
            info.RedirectStandardError = true;
            info.StandardOutputEncoding = Encoding.UTF8;
            info.StandardErrorEncoding = Encoding.UTF8;

            try
            {
                using (Process process = new Process())
                {
                    process.StartInfo = info;
                    process.OutputDataReceived += delegate(object outputSender, DataReceivedEventArgs outputArgs)
                    {
                        if (outputArgs.Data != null) AppendLog(outputArgs.Data + Environment.NewLine);
                    };
                    process.ErrorDataReceived += delegate(object errorSender, DataReceivedEventArgs errorArgs)
                    {
                        if (errorArgs.Data != null) AppendLog(errorArgs.Data + Environment.NewLine);
                    };
                    process.Start();
                    process.BeginOutputReadLine();
                    process.BeginErrorReadLine();
                    process.WaitForExit();
                    if (process.ExitCode == 0)
                    {
                        successes++;
                        AppendLog("完成。" + Environment.NewLine);
                    }
                    else
                    {
                        failures++;
                        AppendLog("失败，退出代码：" + process.ExitCode + Environment.NewLine);
                    }
                }
            }
            catch (Exception error)
            {
                failures++;
                AppendLog("启动处理流程失败：" + error + Environment.NewLine);
            }
        }

        int finalSuccesses = successes;
        int finalFailures = failures;
        BeginInvoke(new Action(delegate()
        {
            chooseButton.Enabled = true;
            statusLabel.Text = "处理结束：成功 " + finalSuccesses + "，失败 " + finalFailures + "。";
            MessageBox.Show(
                this,
                "成功 " + finalSuccesses + "，失败 " + finalFailures + "。",
                "处理结束",
                MessageBoxButtons.OK,
                finalFailures == 0 ? MessageBoxIcon.Information : MessageBoxIcon.Warning
            );
        }));
    }

    private void SetStatus(string value)
    {
        BeginInvoke(new Action(delegate() { statusLabel.Text = value; }));
    }

    private void AppendLog(string value)
    {
        BeginInvoke(new Action(delegate()
        {
            logBox.AppendText(value);
            logBox.SelectionStart = logBox.TextLength;
            logBox.ScrollToCaret();
        }));
    }

    private void OpenResults(object sender, EventArgs args)
    {
        Directory.CreateDirectory(results);
        Process.Start("explorer.exe", "\"" + results + "\"");
    }
}

internal static class ScientificPdfCleanerLauncher
{
    [STAThread]
    private static void Main()
    {
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        Application.Run(new CleanerForm(AppDomain.CurrentDomain.BaseDirectory));
    }
}
