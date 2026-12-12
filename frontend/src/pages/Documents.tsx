import { useEffect, useState } from "react";
import { deleteDocument, listDocuments, reindexDocument, uploadDocument } from "../api/client";
import { useAuth } from "../context/AuthContext";
import type { Document } from "../types";

const ALL_ROLES = ["admin", "manager", "employee", "guest"];

function UploadPanel({ onUploaded }: { onUploaded: (doc: Document) => void }) {
  const { user } = useAuth();
  const isAdmin = user?.role === "admin";

  const [file, setFile] = useState<File | null>(null);
  const [allowedRoles, setAllowedRoles] = useState<string[]>([]);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  function toggleRole(role: string) {
    setAllowedRoles((prev) =>
      prev.includes(role) ? prev.filter((r) => r !== role) : [...prev, role]
    );
  }

  async function handleUpload() {
    if (!file) return;
    setUploading(true);
    setError(null);
    try {
      // "*" means everyone; otherwise join selected roles
      const rolesValue = !isAdmin || allowedRoles.length === 0
        ? "*"
        : allowedRoles.join(",");
      const doc = await uploadDocument(file, rolesValue);
      onUploaded(doc);
      setFile(null);
      setAllowedRoles([]);
    } catch (err) {
      setError(String(err));
    } finally {
      setUploading(false);
    }
  }

  return (
    <div className="upload-panel">
      <h3>Upload Document</h3>
      <div className="upload-row">
        <input
          type="file"
          accept=".pdf,.docx,.txt,.md,.csv"
          onChange={(e) => setFile(e.target.files?.[0] ?? null)}
        />
        <button
          className="btn-primary"
          onClick={handleUpload}
          disabled={!file || uploading}
        >
          {uploading ? "Uploading…" : "Upload"}
        </button>
      </div>

      {isAdmin && (
        <div className="role-access-selector">
          <label>Restrict access to roles (leave empty = everyone):</label>
          <div className="role-checkboxes">
            {ALL_ROLES.map((role) => (
              <label key={role} className="role-check">
                <input
                  type="checkbox"
                  checked={allowedRoles.includes(role)}
                  onChange={() => toggleRole(role)}
                />
                {role}
              </label>
            ))}
          </div>
        </div>
      )}

      {error && <p className="error-banner">{error}</p>}
    </div>
  );
}

export function DocumentsPage() {
  const { user } = useAuth();
  const [docs, setDocs] = useState<Document[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  async function refresh() {
    setLoading(true);
    setError(null);
    try {
      const data = await listDocuments();
      setDocs(data.documents);
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => { refresh(); }, []);

  async function handleDelete(id: string) {
    if (!confirm("Delete this document and its chunks?")) return;
    try {
      await deleteDocument(id);
      setDocs((prev) => prev.filter((d) => d.id !== id));
    } catch (err) {
      setError(String(err));
    }
  }

  async function handleReindex(id: string) {
    try {
      await reindexDocument(id);
      await refresh();
    } catch (err) {
      setError(String(err));
    }
  }

  const statusBadge = (doc: Document) => {
    const cls = doc.is_indexed ? "badge-indexed" : "badge-pending";
    const label = doc.is_indexed ? `indexed (${doc.chunk_count} chunks)` : doc.status;
    return <span className={`badge ${cls}`}>{label}</span>;
  };

  const rolesBadge = (roles: string) => {
    if (!roles || roles === "*") return <span className="badge badge-roles-open">all</span>;
    return (
      <span className="badge badge-roles-restricted" title={roles}>
        {roles}
      </span>
    );
  };

  return (
    <div className="docs-page">
      <h2>Documents</h2>

      <UploadPanel onUploaded={(doc) => setDocs((prev) => [doc, ...prev])} />

      {error && <p className="error-banner">{error}</p>}

      {loading ? (
        <p>Loading…</p>
      ) : docs.length === 0 ? (
        <p className="empty-state">No documents yet. Upload one above.</p>
      ) : (
        <table className="docs-table">
          <thead>
            <tr>
              <th>File</th>
              <th>Type</th>
              <th>Status</th>
              <th>Access</th>
              <th>Actions</th>
            </tr>
          </thead>
          <tbody>
            {docs.map((doc) => (
              <tr key={doc.id}>
                <td>{doc.filename}</td>
                <td>{doc.source_type}</td>
                <td>{statusBadge(doc)}</td>
                <td>{rolesBadge(doc.allowed_roles)}</td>
                <td className="doc-actions">
                  <button onClick={() => handleReindex(doc.id)}>Re-index</button>
                  {user?.role === "admin" && (
                    <button onClick={() => handleDelete(doc.id)} className="btn-danger">
                      Delete
                    </button>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
}
