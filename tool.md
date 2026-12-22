# External Cloud Tools (`gdrive` & `colab`)

本文档声明当前重构任务可用的外部云端 CLI 工具及其调用约定。在 Windows PowerShell 会话中调用前，请先显式导出代理环境变量：

```powershell
$env:HTTP_PROXY="http://127.0.0.1:7897"
$env:HTTPS_PROXY="http://127.0.0.1:7897"
```

---

## 1. Google Drive CLI (`gdrive`)

- **来源与版本**：Antigravity `gdrive` 插件 CLI（`gdrive version cl/1015343799`）
- **认证状态**：已连接 Google 账号（`yuanshenmi985@gmail.com`），通过插件托管 OAuth2，直接调用裸命令 `gdrive` 即可（不要使用脚本绝对路径，也不要运行 `gdrive auth login`）。
- **已验证连通性**：`gdrive readonly quota` 正常返回（`Used: 12.5 GB / Limit: 5120.0 GB`）。
- **注意事项**：
  - 优先使用 `readonly` 子命令；未经明确确认，不得执行 `mutate` 删除/清空回收站或放宽分享权限等不可逆操作。
  - 上传 `.ipynb` 时需指定 `--mime-type "application/vnd.google.colaboratory"`。
  - 若偶发 `403 RATE_LIMIT_EXCEEDED`（共享 OAuth 项目每分钟请求配额限流），稍后重试即可，并非认证失效。

### 常用命令

```powershell
# 查看配额与浏览
gdrive readonly quota
gdrive readonly ls --max 50
gdrive readonly ls <FOLDER_ID> --max 50
gdrive readonly search --name-contains "<keyword>"
gdrive readonly tree <FOLDER_ID>

# 上传 / 下载 / 更新
gdrive readonly download <FILE_ID> --out <local_path>
gdrive mutate upload <local_path> --parent <FOLDER_ID>
gdrive mutate upload <notebook.ipynb> --mime-type "application/vnd.google.colaboratory" --parent <FOLDER_ID>
gdrive mutate update <FILE_ID> <local_path>
gdrive mutate mkdir "<folder_name>" --parent <FOLDER_ID>
```

---

## 2. Google Colab CLI (`colab`)

- **命令与版本**：`colab`（`D:\python3.12\Scripts\colab.exe`，`Version: 0.8.0`）
- **认证状态**：已完成 OAuth2 授权。
- **已验证连通性**：`colab usage` 正常返回（`Current balance: 396.54 compute units`，`Usage rate: 0.00/hr`，`Active assignments: 0`）。
- **注意事项**：
  - 执行远程任务后务必确认释放 VM / 停止会话，避免持续消耗计算单元（CU）。
  - 可配合 `colab drivemount` 在 Colab VM 内挂载 Google Drive，用于大模型权重、音频素材或中间产物的读写。

### 常用命令

```powershell
# 账号与会话状态
colab version
colab usage
colab sessions
colab status

# 会话与远程执行
colab new                     # 创建新会话
colab run <script.py>         # 在临时 VM 上运行脚本并自动释放
colab exec ...                # 在已有会话中执行代码
colab install ...             # 在 VM 上安装 Python 包
colab drivemount ...          # 在 VM 内挂载 Google Drive
colab upload ...              # 上传文件到会话
colab download ...            # 从会话下载文件
colab ls                      # 列出远端会话文件
colab stop                    # 停止会话释放资源
```
