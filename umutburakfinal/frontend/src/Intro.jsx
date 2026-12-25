import { Pencil } from "./motion";

export default function Intro({ phase }) {
  if (phase === "off") return null;
  return (
    <div className={`intro ${phase}`} aria-hidden="true">
      <div className="intro-half top">
        <span className="intro-word">CV Matcher</span>
        <span className="intro-line" />
      </div>
      <div className="intro-half bottom" />
      <Pencil className="intro-pencil" />
    </div>
  );
}
