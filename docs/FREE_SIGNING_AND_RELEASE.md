# VoiceBridge Studio — 免费代码签名与供应链溯源说明

本项目的 GitHub Actions 发布流程（[.github/workflows/release.yml](../.github/workflows/release.yml)）默认做到 **0 元开箱完成三端自动化打包 + 密码学防篡改签名**，同时为需要消除系统弹窗的正式分发预留了零改代码升级口。

---

## 一、三层 100% 免费签名方案（开箱即用，零费用）

| 层次 | 技术机制 | 费用 | 解决什么问题 | 用户验证命令 |
| :--- | :--- | :---: | :--- | :--- |
| **1. GitHub SLSA Build Provenance** | `actions/attest-build-provenance@v2` | **免费** | 密码学证明安装包确实由本 GitHub 仓库的指定 Commit 和 Workflow 编译，防止供应链投毒与二次打包 | `gh attestation verify <安装包> --owner <你的GitHub用户名>` |
| **2. Sigstore Cosign OIDC 无密钥签名** | `sigstore/cosign-installer@v3` + Rekor 透明日志 | **免费** | 为每个 `.dmg`/`.exe`/`.msi`/`.deb`/`.AppImage` 与 `SHA256SUMS.txt` 生成独立 `.sigstore.json` 签名包 | `cosign verify-blob --bundle <文件>.sigstore.json ...` |
| **3. macOS Ad-hoc 深度签名** | `codesign --force --deep --sign -` | **免费** | 满足 Apple Silicon arm64 二进制强制签名校验（`codesign --verify --deep --strict` 通过），本地及内测分发免付费证书 | 首次从浏览器下载后执行一次：`xattr -cr /Applications/VoiceBridgeStudio.app` |

---

## 二、Windows 免费正式 Authenticode 签名（开源项目专享）

如果你想彻底消除 Windows SmartScreen 的「未知发布者」提示，推荐申请 **SignPath Foundation 免费开源签名计划**（面向公开 GitHub 开源项目完全免费）：

1. 仓库公开托管至 GitHub 且包含开源协议（本项目已配 [MIT LICENSE](../LICENSE)）与自动化构建工作流；
2. 前往 [https://signpath.org/about-foundation](https://signpath.org/about-foundation) 提交开源项目免费签名申请；
3. 审批通过后，在 GitHub 仓库 `Settings -> Secrets and variables -> Actions` 填入：
   - **Secret**：`SIGNPATH_API_TOKEN`
   - **Variables**：`SIGNPATH_ORG_ID`、`SIGNPATH_PROJECT_SLUG`（默认 `voicebridge-studio`）、`SIGNPATH_POLICY_SLUG`（默认 `release-signing`）
4. 下次打 Tag（如 `git tag v2.0.0 && git push --tags`）时，`.github/workflows/release.yml` 会**自动启用 SignPath 正式 Windows Authenticode 签名**，无需改一行 YAML。

---

## 三、关于 macOS 公证（Notarization）的诚实说明

- **事实边界**：Apple Gatekeeper 的免 `xattr -cr` 公证（Notarization）硬性要求 Apple Developer ID 证书（Apple 官方年费 \$99/年），**不存在合规的免费公证替代方案**。
- **预留自动升级口**：若未来购买 Apple Developer 账号，只需在 GitHub Secrets 中配置 `APPLE_CERTIFICATE`（Base64 `.p12`）、`APPLE_CERTIFICATE_PASSWORD`、`APPLE_SIGNING_IDENTITY`、`APPLE_ID`、`APPLE_APP_SPECIFIC_PASSWORD`、`APPLE_TEAM_ID`，工作流会自动切换为正式签名 + Apple 公证。

---

## 四、一键发版操作（本地准备好后）

```bash
# 1. 打版本标签并推送即可触发三端自动构建 + 免费签名 + GitHub Release
git tag v2.0.0
git push origin v2.0.0
```
