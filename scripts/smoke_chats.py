"""Verify normal chat, independent conversations, and resumed memory over HTTPS."""
import argparse
import json
import httpx


def run(url):
    with httpx.Client(base_url=url,timeout=90) as client:
        client.post('/api/session').raise_for_status()
        ids=[]
        def ask(cid, text):
            response=client.post('/api/chat',json={'conversation_id':cid,'question':text,'mode':'chat'})
            response.raise_for_status()
            event=json.loads(response.text.splitlines()[-1])
            if event['type']!='done':raise RuntimeError(event.get('text','Incomplete response'))
            assert event['metrics']['route']=='general chat'
            return event['answer']
        try:
            for _ in range(2):
                response=client.post('/api/conversations');response.raise_for_status();ids.append(response.json()['id'])
            ask(ids[0],'Remember my fictional project codename: Silver Orchard. Reply briefly.')
            assert '4' in ask(ids[1],'What is 2 + 2? Reply with the number only.')
            resumed=ask(ids[0],'What is my project codename?')
            assert 'silver orchard' in resumed.lower()
            first=client.get('/api/history',params={'conversation_id':ids[0]}).json()
            second=client.get('/api/history',params={'conversation_id':ids[1]}).json()
            assert len(first)==4 and len(second)==2
            assert 'Silver Orchard' not in json.dumps(second)
            print(json.dumps({'status':'passed','normal_chat_without_sources':True,'independent_chats':True,
                              'reopened_chat_memory':True,'resumed_answer':resumed},indent=2))
        finally:
            for cid in ids:client.delete('/api/conversations/'+cid)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--url',required=True)
    run(parser.parse_args().url)
