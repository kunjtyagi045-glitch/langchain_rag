import { useState } from "react";
import { AuthProvider, ROLE_COLORS, useAuth } from "./context/AuthContext";
import { LoginPage } from "./pages/Login";
import { ChatPage } from "./pages/Chat";
import { DocumentsPage } from "./pages/Documents";

type Tab = "chat" | "documents";

function AppInner() {
  const { user, loading, logout } = useAuth();
  const [tab, setTab] = useState<Tab>("chat");

  if (loading) {
    return <div className="app-loading">Loading…</div>;
  }

  if (!user) {
    return <LoginPage />;
  }

  const roleColor = ROLE_COLORS[user.role];

  return (
    <div className="app">
      <nav className="app-nav">
        <div className="nav-left">
          <button
            className={`nav-tab ${tab === "chat" ? "active" : ""}`}
            onClick={() => setTab("chat")}
          >
            Chat
          </button>
          <button
            className={`nav-tab ${tab === "documents" ? "active" : ""}`}
            onClick={() => setTab("documents")}
          >
            Documents
          </button>
        </div>

        <div className="nav-right">
          <span className="role-badge" style={{ background: roleColor }}>
            {user.role}
          </span>
          <span className="user-email">{user.email}</span>
          <button className="logout-btn" onClick={logout}>
            Sign out
          </button>
        </div>
      </nav>

      <main className="app-main">
        {tab === "chat" ? <ChatPage /> : <DocumentsPage />}
      </main>
    </div>
  );
}

export default function App() {
  return (
    <AuthProvider>
      <AppInner />
    </AuthProvider>
  );
}
