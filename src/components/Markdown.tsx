import ReactMarkdown, { type Components } from "react-markdown";
import remarkBreaks from "remark-breaks";
import remarkGfm from "remark-gfm";

/**
 * Answer text rendered as GitHub-flavored Markdown.
 *
 * `react-markdown` builds React elements from the Markdown AST instead of
 * injecting HTML, so raw HTML in model output is never executable. Single
 * line breaks are preserved (`remark-breaks`) because chat-style answers use
 * them intentionally for short lines and lists.
 */
const remarkPlugins = [remarkGfm, remarkBreaks];

const components: Components = {
  a: ({ node: _node, ...props }) => (
    <a {...props} target="_blank" rel="noopener noreferrer" />
  ),
  table: ({ node: _node, ...props }) => (
    <div className="md-table-wrap">
      <table {...props} />
    </div>
  ),
  input: ({ node: _node, ...props }) => <input {...props} disabled readOnly />,
};

export default function Markdown({
  children,
  className = "",
}: {
  children: string;
  className?: string;
}) {
  return (
    <div className={`md ${className}`.trim()}>
      <ReactMarkdown remarkPlugins={remarkPlugins} components={components}>
        {children}
      </ReactMarkdown>
    </div>
  );
}
