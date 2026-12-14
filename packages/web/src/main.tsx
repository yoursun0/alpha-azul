import { createRoot } from "react-dom/client";
import "./styles.css";
import { KilnApp } from "./KilnApp";

const root = document.getElementById("root");
if (!root) throw new Error("missing root");
createRoot(root).render(<KilnApp />);
