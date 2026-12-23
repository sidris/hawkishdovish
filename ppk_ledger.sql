-- Run once in Supabase SQL Editor. Only new lab objects are created.
begin;
create schema ppk_lab_v1;
revoke all on schema ppk_lab_v1 from public, anon, authenticated;
create table ppk_lab_v1.config (
    singleton boolean primary key default true check(singleton),
    token text not null default (gen_random_uuid()::text || gen_random_uuid()::text),
    monthly_limit bigint not null default 5000000 check(monthly_limit >= 0)
);
insert into ppk_lab_v1.config default values;
create table ppk_lab_v1.reviews (
    fingerprint text primary key check(fingerprint ~ '^[a-f0-9]{64}$'),
    ticket uuid not null default gen_random_uuid(),
    created_at timestamptz not null default now(),
    meeting date not null,
    provider text not null check(provider in ('OpenAI','Claude','Gemini')),
    model text not null,
    reserved bigint not null check(reserved > 0),
    cost bigint check(cost >= 0),
    usage_data jsonb,
    status text not null default 'pending' check(status in ('pending','done','uncertain','invalid')),
    result jsonb
);
alter table ppk_lab_v1.config enable row level security;
alter table ppk_lab_v1.reviews enable row level security;
revoke all on all tables in schema ppk_lab_v1 from public, anon, authenticated;

create function public.ppk_lab_ledger_v1(op text, args jsonb, access_token text)
returns jsonb language plpgsql security definer set search_path = '' as $$
declare
    cfg ppk_lab_v1.config%rowtype;
    spent bigint;
    amount bigint;
    bill bigint;
    receipt uuid;
    since timestamptz := date_trunc('month',now() at time zone 'UTC') at time zone 'UTC';
    fid text := args->>'fingerprint';
begin
    select * into strict cfg from ppk_lab_v1.config;
    if coalesce(current_setting('request.jwt.claims',true)::jsonb->>'role','') <> 'service_role'
        and access_token is distinct from cfg.token then
        return jsonb_build_object('state','denied');
    end if;
    if op in ('reserve','finish') then
        select * into strict cfg from ppk_lab_v1.config for update;
    end if;
    select coalesce(sum(coalesce(cost,reserved)),0) into spent
        from ppk_lab_v1.reviews where created_at >= since;
    if op = 'read' then
        return jsonb_build_object('state','ok','limit',cfg.monthly_limit,'spent',spent,
            'rows',coalesce((select jsonb_agg(to_jsonb(r)-'ticket' order by created_at desc)
                from ppk_lab_v1.reviews r),'[]'::jsonb));
    elsif op = 'reserve' then
        if exists(select 1 from ppk_lab_v1.reviews where fingerprint=fid) then
            return jsonb_build_object('state','duplicate');
        end if;
        amount := (args->>'reserved')::bigint;
        if spent + amount > cfg.monthly_limit then
            return jsonb_build_object('state','budget');
        end if;
        insert into ppk_lab_v1.reviews(fingerprint,meeting,provider,model,reserved)
        values(fid,(args->>'meeting')::date,args->>'provider',args->>'model',amount)
        returning ticket into receipt;
        return jsonb_build_object('state','reserved','ticket',receipt);
    elsif op = 'finish' then
        bill := (args->>'cost')::bigint;
        update ppk_lab_v1.reviews set status=args->>'status', cost=bill,
            usage_data=args->'usage', result=args->'result'
        where fingerprint=fid and ticket=(args->>'ticket')::uuid and status='pending'
            and args->>'status' in ('done','uncertain','invalid');
        if found then return jsonb_build_object('state','saved'); end if;
    end if;
    return jsonb_build_object('state','blocked');
end;
$$;
revoke all on function public.ppk_lab_ledger_v1(text,jsonb,text) from public, authenticated;
grant execute on function public.ppk_lab_ledger_v1(text,jsonb,text) to anon, service_role;
notify pgrst, 'reload schema';
commit;
