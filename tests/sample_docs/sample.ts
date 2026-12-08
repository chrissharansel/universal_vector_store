export interface User {
  id: number;
  name: string;
}

export function describe(u: User): string {
  return `${u.id}: ${u.name}`;
}
