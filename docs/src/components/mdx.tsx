import type { ComponentProps } from "react";
import defaultMdxComponents from "fumadocs-ui/mdx";
import { DocsBody } from "fumadocs-ui/layouts/docs/page";
import type { MDXComponents } from "mdx/types";
import { siteBase } from "@/lib/shared";

/** Content links to `/docs/...`, and the site is served under its base. */
function Link({ href, ...props }: ComponentProps<"a">) {
  const Anchor = defaultMdxComponents.a;
  return <Anchor href={href?.startsWith("/") ? siteBase + href : href} {...props} />;
}

export function getMDXComponents(components?: MDXComponents) {
  return {
    ...defaultMdxComponents,
    a: Link,
    ...components,
  } satisfies MDXComponents;
}

// for the Fumadocs integration, `wrapper` gives the content its prose styles
export default getMDXComponents({ wrapper: DocsBody });
