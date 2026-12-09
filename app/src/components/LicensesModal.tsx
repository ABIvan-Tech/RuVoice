import { MODEL_LICENSES } from "../legal";

export function LicensesModal({ onClose }: { onClose: () => void }) {
  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div
        className="modal-card dict-modal"
        style={{ maxWidth: 760, width: "92vw" }}
        onClick={(e) => e.stopPropagation()}
      >
        <div className="dict-head">
          <h3>Лицензии и права использования</h3>
          <button className="btn-ghost" type="button" onClick={onClose}>
            Закрыть
          </button>
        </div>

        <div className="dict-section-title" style={{ lineHeight: 1.5 }}>
          Сгенерированное аудио можно использовать коммерчески (игры, видео, коммерческие проекты) при
          соблюдении прав на исходные голосовые сэмплы. Полные тексты лицензий включены в{" "}
          <code>THIRD_PARTY_NOTICES.md</code> в составе дистрибутива.
        </div>

        <div style={{ overflowX: "auto" }}>
          <table
            style={{
              width: "100%",
              borderCollapse: "collapse",
              fontSize: 12,
              lineHeight: 1.4,
            }}
          >
            <thead>
              <tr style={{ textAlign: "left", borderBottom: "1px solid var(--border-subtle)" }}>
                <th style={{ padding: "8px 6px" }}>Модель / компонент</th>
                <th style={{ padding: "8px 6px" }}>Лицензия</th>
                <th style={{ padding: "8px 6px" }}>Коммерция</th>
                <th style={{ padding: "8px 6px" }}>Атрибуция и первоисточник</th>
              </tr>
            </thead>
            <tbody>
              {MODEL_LICENSES.map((item) => (
                <tr key={item.name} style={{ borderBottom: "1px solid var(--border-subtle)" }}>
                  <td style={{ padding: "8px 6px", verticalAlign: "top" }}>
                    <strong>{item.name}</strong>
                    <div style={{ color: "var(--text-muted)", fontSize: 11 }}>{item.version}</div>
                  </td>
                  <td style={{ padding: "8px 6px", verticalAlign: "top", whiteSpace: "nowrap" }}>
                    {item.license}
                  </td>
                  <td style={{ padding: "8px 6px", verticalAlign: "top" }}>{item.commercial}</td>
                  <td style={{ padding: "8px 6px", verticalAlign: "top" }}>
                    <div>{item.attribution}</div>
                    {item.url ? (
                      <a
                        href={item.url}
                        target="_blank"
                        rel="noreferrer"
                        style={{ color: "#38bdf8", fontSize: 11, wordBreak: "break-all" }}
                      >
                        {item.url}
                      </a>
                    ) : (
                      <span style={{ color: "var(--text-muted)", fontSize: 11 }}>
                        Локальный проект (см. LICENSE)
                      </span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="dict-footer" style={{ justifyContent: "flex-start" }}>
          <span style={{ fontSize: 11, color: "var(--text-muted)" }}>
            Запрещено клонировать голос без прав или согласия владельца записи. ПО поставляется «как есть» (AS IS).
          </span>
        </div>
      </div>
    </div>
  );
}
