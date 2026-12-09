import Chat from "../components/Chat";
import Health from "../components/Health";

export default function Page() {
  return (
    <main className="page">
      <header className="page-head">
        <h1>Ask Maaz&apos;s agent</h1>
        <Health />
      </header>
      <Chat />
    </main>
  );
}
