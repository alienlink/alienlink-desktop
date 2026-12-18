import { useId } from "react";

/** The AlienLink mark, drawn in the current text color (so it follows the theme). */
export function Logo({ size = 22, className = "" }: { size?: number; className?: string }) {
  const id = useId().replace(/:/g, "");
  const mask = `al-${id}`;
  return (
    <svg
      viewBox="0 0 468 640"
      width={size * (468 / 640)}
      height={size}
      role="img"
      aria-label="AlienLink"
      className={`shrink-0 ${className}`}
    >
      <defs>
        <mask id={mask} maskUnits="userSpaceOnUse" x="0" y="0" width="468" height="640">
          <g fill="#fff" stroke="#fff">
            <circle cx="88" cy="60" r="44" stroke="none" />
            <circle cx="340" cy="54" r="44" stroke="none" />
            <line x1="108" y1="92" x2="160" y2="180" strokeWidth="28" strokeLinecap="round" />
            <line x1="320" y1="86" x2="276" y2="180" strokeWidth="28" strokeLinecap="round" />
            <ellipse cx="234" cy="300" rx="212" ry="172" stroke="none" />
            <rect x="168" y="420" width="78" height="96" rx="24" stroke="none" />
          </g>
          <circle cx="234" cy="300" r="110" fill="#000" />
          <circle cx="238" cy="314" r="74" fill="#fff" />
          <circle cx="221" cy="289" r="47" fill="#000" />
          <circle cx="243" cy="271" r="29" fill="#fff" />
          <g fill="none" strokeLinecap="round">
            <rect x="204" y="470" width="220" height="126" rx="63" stroke="#fff" strokeWidth="44" />
            <path d="M176 482 A59 59 0 0 1 176 600" stroke="#000" strokeWidth="74" />
            <rect x="46" y="482" width="190" height="118" rx="59" stroke="#fff" strokeWidth="44" />
          </g>
        </mask>
      </defs>
      <rect width="468" height="640" fill="currentColor" mask={`url(#${mask})`} />
    </svg>
  );
}
