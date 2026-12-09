import { useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";

interface McpConfigPayload {
  daemon_running: boolean;
  python_path: string;
  script_path: string;
  data_dir: string;
  claude_cursor_json: string;
  codex_toml: string;
}

type McpTab = "json" | "claude_cli" | "codex" | "copilot";

function shellQuote(val: string): string {
  return `'${val.replace(/'/g, `'\\''`)}'`;
}

function buildSnippet(config: McpConfigPayload, tab: McpTab): string {
  if (tab === "json") return config.claude_cursor_json;
  if (tab === "codex") return config.codex_toml;
  if (tab === "claude_cli") {
    return [
      "claude mcp add --transport stdio ruvoice \\",
      `  --env RUVOICE_DATA_DIR=${shellQuote(config.data_dir)} \\`,
      `  -- ${shellQuote(config.python_path)} ${shellQuote(config.script_path)}`,
    ].join("\n");
  }
  return JSON.stringify(
    {
      servers: {
        ruvoice: {
          type: "stdio",
          command: config.python_path,
          args: [config.script_path],
          env: {
            RUVOICE_DATA_DIR: config.data_dir,
          },
        },
      },
    },
    null,
    2,
  );
}

const TAB_HINTS: Record<McpTab, string> = {
  json: "Claude Desktop (claude_desktop_config.json), Cursor или Antigravity (AGY: ~/.gemini/antigravity/mcp_config.json).",
  claude_cli: "Выполните команду в терминале для подключения MCP к Claude Code CLI.",
  codex: "Добавьте в ~/.codex/config.toml.",
  copilot: "Добавьте в .vscode/mcp.json проекта или глобальный mcp.json VS Code (GitHub Copilot).",
};

export function McpModal({ onClose }: { onClose: () => void }) {
  const [config, setConfig] = useState<McpConfigPayload | null>(null);
  const [tab, setTab] = useState<McpTab>("json");
  const [copied, setCopied] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    invoke<McpConfigPayload>("get_mcp_config")
      .then(setConfig)
      .catch((e) => setError(String(e)));
  }, []);

  const snippet = config ? buildSnippet(config, tab) : "";

  const handleCopy = async () => {
    if (!snippet) return;
    await navigator.clipboard.writeText(snippet);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card dict-modal" onClick={(e) => e.stopPropagation()}>
        <div className="dict-head">
          <h3>Подключение MCP (Claude / Codex / Copilot / AGY)</h3>
          <button className="btn-ghost" type="button" onClick={onClose}>
            Закрыть
          </button>
        </div>

        {config && (
          <div className="dict-section-title">
            Статус демона: {config.daemon_running ? "готов к работе (локальный stdio поверх демона)" : "не запущен"}
          </div>
        )}

        {error && <div className="inline-error">{error}</div>}

        <div className="dict-io" style={{ flexWrap: "wrap" }}>
          <button
            className={`btn-ghost btn-sm ${tab === "json" ? "active" : ""}`}
            type="button"
            onClick={() => setTab("json")}
          >
            Claude / Cursor / AGY (JSON)
          </button>
          <button
            className={`btn-ghost btn-sm ${tab === "claude_cli" ? "active" : ""}`}
            type="button"
            onClick={() => setTab("claude_cli")}
          >
            Claude CLI
          </button>
          <button
            className={`btn-ghost btn-sm ${tab === "codex" ? "active" : ""}`}
            type="button"
            onClick={() => setTab("codex")}
          >
            Codex (TOML)
          </button>
          <button
            className={`btn-ghost btn-sm ${tab === "copilot" ? "active" : ""}`}
            type="button"
            onClick={() => setTab("copilot")}
          >
            Copilot / VS Code
          </button>
        </div>

        <div className="dict-section-title" style={{ fontSize: 12, opacity: 0.85 }}>
          {TAB_HINTS[tab]}
        </div>

        <pre
          style={{
            margin: 0,
            padding: "10px 12px",
            borderRadius: 8,
            background: "var(--bg-base)",
            border: "1px solid var(--border-subtle)",
            fontSize: 12,
            overflowX: "auto",
            whiteSpace: "pre",
          }}
        >
          {snippet || "Загрузка…"}
        </pre>

        <div className="dict-footer">
          <button className="btn-primary" type="button" disabled={!snippet} onClick={handleCopy}>
            {copied ? "Скопировано!" : "Скопировать конфиг"}
          </button>
        </div>
      </div>
    </div>
  );
}
