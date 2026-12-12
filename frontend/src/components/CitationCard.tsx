import type { Citation } from "../types";

interface Props {
  citation: Citation;
}

export function CitationCard({ citation }: Props) {
  const label = citation.filename || citation.source_url || `Source ${citation.index}`;
  const href = citation.source_url ?? undefined;

  return (
    <div
      className={`citation-card ${citation.is_cited ? "cited" : "uncited"}`}
      title={citation.excerpt}
    >
      <span className="citation-index">[{citation.index}]</span>
      <div className="citation-body">
        {href ? (
          <a href={href} target="_blank" rel="noreferrer" className="citation-label">
            {label}
          </a>
        ) : (
          <span className="citation-label">{label}</span>
        )}
        {citation.page != null && (
          <span className="citation-page">p.{citation.page}</span>
        )}
        <p className="citation-excerpt">{citation.excerpt.slice(0, 160)}…</p>
      </div>
    </div>
  );
}
