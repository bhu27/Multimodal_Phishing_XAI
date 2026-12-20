export function formatImpact(value) {
  const number = Number(value);
  if (!Number.isFinite(number)) return "N/A";
  return `${number > 0 ? "+" : ""}${number.toFixed(4)}`;
}

export function formatTimestamp(isoString) {
  if (!isoString) return "";
  try {
    const date = new Date(isoString);
    return date.toLocaleString([], {
      month: "short",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch {
    return "";
  }
}

export function truncateText(text, max = 72) {
  const clean = String(text || "").replace(/\s+/g, " ").trim();
  if (clean.length <= max) return clean;
  return `${clean.slice(0, max - 1)}…`;
}

/**
 * Parses inline markdown (**bold**, `code`) into React-friendly segments
 * without using dangerouslySetInnerHTML.
 */
export function parseInlineTokens(text) {
  const parts = [];
  const regex = /(\*\*[^*]+\*\*|`[^`]+`)/g;
  let lastIndex = 0;
  let match;

  while ((match = regex.exec(text)) !== null) {
    if (match.index > lastIndex) {
      parts.push({ type: "text", content: text.slice(lastIndex, match.index) });
    }
    const token = match[0];
    if (token.startsWith("**") && token.endsWith("**")) {
      parts.push({ type: "bold", content: token.slice(2, -2) });
    } else if (token.startsWith("`") && token.endsWith("`")) {
      parts.push({ type: "code", content: token.slice(1, -1) });
    }
    lastIndex = regex.lastIndex;
  }

  if (lastIndex < text.length) {
    parts.push({ type: "text", content: text.slice(lastIndex) });
  }

  return parts;
}

/**
 * Parses LLM markdown text into structured blocks: headings, bullet lists,
 * ordered lists, and paragraphs.
 */
export function parseMarkdownBlocks(markdown) {
  const lines = String(markdown || "").replace(/\r\n/g, "\n").split("\n");
  const blocks = [];
  let currentList = null;

  const flushList = () => {
    if (currentList) {
      blocks.push(currentList);
      currentList = null;
    }
  };

  for (const rawLine of lines) {
    const line = rawLine.trim();

    if (!line) {
      flushList();
      continue;
    }

    const headingMatch = line.match(/^(#{1,4})\s+(.+)$/);
    if (headingMatch) {
      flushList();
      blocks.push({
        type: "heading",
        level: headingMatch[1].length,
        content: headingMatch[2].replace(/\*\*/g, ""),
      });
      continue;
    }

    // Also treat standalone "**Heading:**" lines as section subheadings
    const boldHeadingMatch = line.match(/^\*\*([^*]{3,70}):?\*\*$/);
    if (boldHeadingMatch) {
      flushList();
      blocks.push({
        type: "heading",
        level: 3,
        content: boldHeadingMatch[1],
      });
      continue;
    }

    const bulletMatch = line.match(/^[-*•]\s+(.+)$/);
    if (bulletMatch) {
      if (!currentList || currentList.type !== "ul") {
        flushList();
        currentList = { type: "ul", items: [] };
      }
      currentList.items.push(bulletMatch[1]);
      continue;
    }

    const orderedMatch = line.match(/^\d+[.)]\s+(.+)$/);
    if (orderedMatch) {
      if (!currentList || currentList.type !== "ol") {
        flushList();
        currentList = { type: "ol", items: [] };
      }
      currentList.items.push(orderedMatch[1]);
      continue;
    }

    flushList();
    blocks.push({ type: "paragraph", content: line });
  }

  flushList();
  return blocks;
}

export function buildMarkdownReport(result, inputText) {
  const det = result?.detection_result || {};
  const assessment = result?.agent_assessment || {};
  const lines = [
    `# PhishGuard AI — Investigation Report`,
    ``,
    `- **Modality:** ${result?.modality || "UNKNOWN"}`,
    `- **Verdict:** ${det.prediction || "UNKNOWN"}`,
    `- **Confidence:** ${Number(det.confidence ?? 0).toFixed(2)}%`,
    `- **Risk Level:** ${det.risk_level || "N/A"} (${det.risk_score ?? "N/A"}%)`,
    `- **Model:** ${det.model || "N/A"}`,
    `- **Agent Review Status:** ${assessment.review_status || "N/A"}`,
    ``,
    `## Submitted Input`,
    "```",
    String(inputText || "").trim(),
    "```",
  ];

  if (det.explanation) {
    lines.push("", "## Model Explanation", det.explanation);
  }

  if (Array.isArray(det.explanation_factors) && det.explanation_factors.length) {
    lines.push("", "## Top SHAP Factors");
    det.explanation_factors.slice(0, 10).forEach((f, idx) => {
      const impact = Number(f.shap_impact ?? f.shap_value ?? 0);
      lines.push(
        `${idx + 1}. **${f.description || f.feature}** — ${f.direction || "N/A"} (${formatImpact(impact)})`
      );
    });
  }

  if (assessment.reason) {
    lines.push("", "## Agentic AI Assessment", assessment.reason);
  }

  if (result?.ai_analysis) {
    lines.push("", "## AI Investigation Report", result.ai_analysis);
  }

  return lines.join("\n");
}
