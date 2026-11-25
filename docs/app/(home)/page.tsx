import Link from 'next/link';

export default function HomePage() {
  return (
    <main className="mx-auto flex w-full max-w-3xl flex-1 flex-col justify-center px-6 py-20">
      <h1 className="text-5xl font-semibold tracking-tight">binal</h1>
      <p className="mt-4 text-lg text-fd-muted-foreground">
        Declarative, type-safe binary modeling for Python.
      </p>
      <Link href="/docs" className="mt-8 w-fit rounded-md bg-fd-primary px-4 py-2 font-medium text-fd-primary-foreground">
        Read the documentation
      </Link>
    </main>
  );
}
