import type { APIRoute, GetStaticPaths, InferGetStaticPropsType } from "astro";
import { docsLlms } from "@/lib/source";
import { siteBase } from "@/lib/shared";

export const prerender = true;

export const getStaticPaths = (async () => {
  const paths: { params: { path: string }; props: { file: string } }[] = [];
  for (const file of await docsLlms.files()) {
    // docsLlms paths carry the site base (e.g. /binal/docs/api/codecs.md).
    // The route path must not, or the output would land under dist/binal/
    // and be served at a doubled base on GitHub Pages.
    const stripped = file.startsWith(siteBase) ? file.slice(siteBase.length) : file;
    paths.push({ params: { path: decodeURI(stripped.slice(1)) }, props: { file } });
  }
  return paths;
}) satisfies GetStaticPaths;

type Props = InferGetStaticPropsType<typeof getStaticPaths>;

export const GET: APIRoute<Props> = async ({ props }) => (await docsLlms.serve(props.file))!;
