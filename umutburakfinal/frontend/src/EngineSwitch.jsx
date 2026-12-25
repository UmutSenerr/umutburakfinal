import { useId } from "react";

const OPTIONS = [["local", "Yerel"], ["cloud", "API"]];

function describe(engine, state, personal) {
  if (state.provider === "none") return state.hint;
  if (engine === "local") return `Bu bilgisayardaki model kullanılır (${state.model}). Metnin dışarı gitmez.`;
  return `OpenRouter kullanılır (${state.model}): daha hızlıdır. ${personal} OpenRouter'a gönderilir.`;
}

// `engines` comes from /status; `value` is shared by every page and remembered.
export default function EngineSwitch({ engines, value, onChange, disabled = false, personal = "CV metnin" }) {
  const name = useId();
  if (!engines) return null;
  return (
    <fieldset className="engine" disabled={disabled}>
      <legend>Yapay zekâ</legend>
      <div className="engine-options">
        {OPTIONS.map(([id, label]) => (
          <label key={id}>
            <input type="radio" name={name} value={id} checked={value === id} onChange={() => onChange(id)} />
            <span>{label}</span>
          </label>
        ))}
      </div>
      <p className="small muted" role="status">{describe(value, engines[value], personal)}</p>
    </fieldset>
  );
}
