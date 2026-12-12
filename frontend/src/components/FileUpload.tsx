import { useRef, useState } from "react";
import { uploadDocument } from "../api/client";
import type { Document } from "../types";

interface Props {
  onUploaded: (doc: Document) => void;
}

export function FileUpload({ onUploaded }: Props) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleFiles(files: FileList | null) {
    if (!files || files.length === 0) return;
    setError(null);
    setUploading(true);
    try {
      for (const file of Array.from(files)) {
        const doc = await uploadDocument(file);
        onUploaded(doc);
      }
    } catch (err) {
      setError(String(err));
    } finally {
      setUploading(false);
      if (inputRef.current) inputRef.current.value = "";
    }
  }

  function handleDrop(e: React.DragEvent) {
    e.preventDefault();
    handleFiles(e.dataTransfer.files);
  }

  return (
    <div
      className="file-upload"
      onDragOver={(e) => e.preventDefault()}
      onDrop={handleDrop}
      onClick={() => inputRef.current?.click()}
      role="button"
      tabIndex={0}
      onKeyDown={(e) => e.key === "Enter" && inputRef.current?.click()}
    >
      <input
        ref={inputRef}
        type="file"
        multiple
        accept=".pdf,.txt,.md,.docx"
        style={{ display: "none" }}
        onChange={(e) => handleFiles(e.target.files)}
      />
      {uploading ? (
        <span className="upload-hint">Uploading…</span>
      ) : (
        <span className="upload-hint">
          Drop files or click to upload (.pdf, .txt, .md, .docx)
        </span>
      )}
      {error && <p className="upload-error">{error}</p>}
    </div>
  );
}
