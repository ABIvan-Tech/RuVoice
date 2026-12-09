import { useState } from "react";
import { CLONE_CONSENT_VERSION } from "../legal";

export function CloneConsentModal({
  voiceFolder,
  onConfirm,
  onCancel,
}: {
  voiceFolder: string;
  onConfirm: () => void;
  onCancel: () => void;
}) {
  const [checked, setChecked] = useState(false);

  return (
    <div className="modal-backdrop" onClick={onCancel}>
      <div className="modal-card dict-modal" style={{ maxWidth: 520 }} onClick={(e) => e.stopPropagation()}>
        <div className="dict-head">
          <h3>Подтверждение прав на клонирование</h3>
          <button className="btn-ghost" type="button" onClick={onCancel}>
            Отмена
          </button>
        </div>

        <div style={{ fontSize: 13, lineHeight: 1.55, display: "grid", gap: 10 }}>
          <p style={{ margin: 0 }}>
            Для синтеза с пользовательскими голосами подтвердите, что вы имеете законное право использовать
            выбранные аудиозаписи.
          </p>
          <div
            style={{
              padding: "8px 10px",
              borderRadius: 8,
              background: "var(--bg-base)",
              border: "1px solid var(--border-subtle)",
              fontSize: 12,
              wordBreak: "break-all",
            }}
          >
            <div>
              <strong>Папка голосов:</strong> {voiceFolder}
            </div>
            <div style={{ color: "var(--text-muted)", marginTop: 2 }}>
              Версия соглашения: {CLONE_CONSENT_VERSION}
            </div>
          </div>

          <label style={{ display: "flex", gap: 8, alignItems: "flex-start", cursor: "pointer" }}>
            <input
              type="checkbox"
              checked={checked}
              onChange={(e) => setChecked(e.target.checked)}
              style={{ marginTop: 3 }}
            />
            <span>У меня есть права на эту запись и голос, а также согласие на синтез речи.</span>
          </label>
        </div>

        <div className="dict-footer">
          <button className="btn-ghost" type="button" onClick={onCancel}>
            Отмена
          </button>
          <button className="btn-primary" type="button" disabled={!checked} onClick={onConfirm}>
            Подтвердить и продолжить
          </button>
        </div>
      </div>
    </div>
  );
}
