import Link from 'next/link';

export default function HomePage() {
  return (
    <div className="flex flex-col justify-center text-center flex-1">
      <h1 className="text-2xl font-bold mb-4">Binal</h1>
      <p>
        Declarative, type-safe binary modeling for Python. Open{' '}
        <Link href="/docs" className="font-medium underline">
          /docs
        </Link>{' '}
        to read the documentation.
      </p>
    </div>
  );
}
